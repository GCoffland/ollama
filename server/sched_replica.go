package server

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"log/slog"
	"math"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

const (
	RequestPriorityLow    = -1
	RequestPriorityNormal = 0
	RequestPriorityHigh   = 1

	prefixHashChunkBytes = 64
	maxPrefixChunks      = 256
)

type requestSchedMetaKey struct{}

type requestSchedMeta struct {
	priority        int
	prefixHashes    []uint64
	estimatedTokens int
	clientID        string
	requestDigest   uint64
	isExplicitRetry bool
}

// ParseRequestPriority parses X-Ollama-Priority ("high", "normal", "low").
// Unrecognized or empty values default to RequestPriorityNormal.
func ParseRequestPriority(raw string) int {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "high":
		return RequestPriorityHigh
	case "low":
		return RequestPriorityLow
	default:
		return RequestPriorityNormal
	}
}

// ComputePromptPrefixHashes computes chained rolling 64-byte block hashes over promptText
// so prefix matching measures the longest contiguous shared prefix between requests.
func ComputePromptPrefixHashes(promptText string) []uint64 {
	promptText = strings.TrimSpace(promptText)
	if promptText == "" {
		return nil
	}
	nChunks := (len(promptText) + prefixHashChunkBytes - 1) / prefixHashChunkBytes
	if nChunks > maxPrefixChunks {
		nChunks = maxPrefixChunks
	}
	hashes := make([]uint64, 0, nChunks)
	h := fnv.New64a()
	for i := range nChunks {
		start := i * prefixHashChunkBytes
		end := min(start+prefixHashChunkBytes, len(promptText))
		_, _ = h.Write([]byte(promptText[start:end]))
		hashes = append(hashes, h.Sum64())
	}
	return hashes
}

// WithRequestSchedulingMeta attaches priority and prompt prefix locality metadata to ctx.
func WithRequestSchedulingMeta(ctx context.Context, priority int, promptText string) context.Context {
	return WithRequestSchedulingMetaFull(ctx, priority, promptText, len(promptText), 0)
}

// WithRequestSchedulingMetaFull attaches priority, prefix hashes over prefixSample, and an
// un-truncated token budget estimate derived from totalPromptBytes and numPredictHint.
func WithRequestSchedulingMetaFull(ctx context.Context, priority int, prefixSample string, totalPromptBytes int, numPredictHint int) context.Context {
	return WithRequestSchedulingMetaAndRetryID(ctx, priority, prefixSample, totalPromptBytes, numPredictHint, "", 0)
}

func WithRequestSchedulingMetaAndRetryID(ctx context.Context, priority int, prefixSample string, totalPromptBytes int, numPredictHint int, clientID string, requestDigest uint64) context.Context {
	return WithRequestSchedulingMetaAndRetry(ctx, priority, prefixSample, totalPromptBytes, numPredictHint, clientID, requestDigest, false)
}

func WithRequestSchedulingMetaAndRetry(ctx context.Context, priority int, prefixSample string, totalPromptBytes int, numPredictHint int, clientID string, requestDigest uint64, isExplicitRetry bool) context.Context {
	if totalPromptBytes < len(prefixSample) {
		totalPromptBytes = len(prefixSample)
	}
	// Structured JSON, code, and numeric records average ~3 bytes/token; reserve conservative
	// prompt + generation headroom so burst arrivals queue rather than over-admitting KV capacity.
	estTokens := max((totalPromptBytes+2)/3, 16)
	if numPredictHint > 0 {
		estTokens += min(numPredictHint, 1024)
	} else if totalPromptBytes > 256 {
		estTokens += 256
	}
	meta := requestSchedMeta{
		priority:        priority,
		prefixHashes:    ComputePromptPrefixHashes(prefixSample),
		estimatedTokens: estTokens,
		clientID:        clientID,
		requestDigest:   requestDigest,
		isExplicitRetry: isExplicitRetry,
	}
	return context.WithValue(ctx, requestSchedMetaKey{}, meta)
}

func schedulingMetaFromContext(ctx context.Context) requestSchedMeta {
	if ctx == nil {
		return requestSchedMeta{priority: RequestPriorityNormal}
	}
	if meta, ok := ctx.Value(requestSchedMetaKey{}).(requestSchedMeta); ok {
		return meta
	}
	return requestSchedMeta{priority: RequestPriorityNormal}
}

// RuntimeAdminConfig represents live-reloadable scheduler parameters exposed via
// SIGHUP and localhost-only GET/POST /api/admin/config.
type RuntimeAdminConfig struct {
	GPUOnly             *bool    `json:"gpu_only,omitempty"`
	MaxReplicasPerModel *int     `json:"max_replicas_per_model,omitempty"`
	KVVRAMBudget        *string  `json:"kv_vram_budget,omitempty"`
	SplitMode           *string  `json:"split_mode,omitempty"`
	TensorSplit         *string  `json:"tensor_split,omitempty"`
	TPThresholdGB       *float64 `json:"tp_threshold_gb,omitempty"`
	HostKVCacheGB       *float64 `json:"host_kv_cache_gb,omitempty"`
	AgingDeadlineMS     *int     `json:"aging_deadline_ms,omitempty"`
}

func initHostKVCacheStoreDir(requiredBytes ...uint64) (dir string, owned bool) {
	if custom := strings.TrimSpace(os.Getenv("OLLAMA_HOST_KV_CACHE_DIR")); custom != "" {
		_ = os.MkdirAll(custom, 0o700)
		return custom, false
	}

	var wantBytes uint64
	if len(requiredBytes) > 0 && requiredBytes[0] > 0 {
		wantBytes = requiredBytes[0]
	} else if raw := strings.TrimSpace(envconfig.HostKVCacheGB()); raw != "" {
		if b, err := llm.ParseHostKVCacheBytes(raw); err == nil {
			wantBytes = b
		}
	}
	// Require at least max(wantBytes, 256 MiB) free on /dev/shm so default 64 MiB container
	// tmpfs mounts automatically fall back to os.TempDir() instead of exhausting POSIX shm.
	minShmBytes := max(wantBytes, 256*uint64(format.MebiByte))

	baseDir := os.TempDir()
	if runtime.GOOS == "linux" {
		if st, err := os.Stat("/dev/shm"); err == nil && st.IsDir() && filesystemHasCapacity("/dev/shm", minShmBytes) {
			baseDir = "/dev/shm"
		}
	}

	uid := os.Getuid()
	pid := os.Getpid()
	prefix := fmt.Sprintf("ollama-l2-kv-%d-", uid)

	// Best-effort reap of orphaned per-daemon L2 directories left behind by dead PIDs.
	if runtime.GOOS != "windows" {
		if entries, err := os.ReadDir(baseDir); err == nil {
			for _, ent := range entries {
				if !ent.IsDir() || !strings.HasPrefix(ent.Name(), prefix) {
					continue
				}
				pidStr := strings.TrimPrefix(ent.Name(), prefix)
				ownerPID, err := strconv.Atoi(pidStr)
				if err != nil || ownerPID <= 0 || ownerPID == pid {
					continue
				}
				if proc, err := os.FindProcess(ownerPID); err == nil {
					if sigErr := proc.Signal(syscall.Signal(0)); errors.Is(sigErr, os.ErrProcessDone) {
						_ = os.RemoveAll(filepath.Join(baseDir, ent.Name()))
					}
				}
			}
		}
	}

	dir = filepath.Join(baseDir, fmt.Sprintf("%s%d", prefix, pid))
	return dir, true
}

func (s *Scheduler) HostKVCacheDir() string {
	wantBytes, _ := s.HostKVCacheBytes()
	s.cfgMu.Lock()
	dir := s.hostKVCacheDir
	owned := s.ownsHostKVCacheDir
	// If hot-reloaded HostKVCacheGB outgrows a daemon-owned /dev/shm directory, migrate to os.TempDir().
	if dir != "" && owned && wantBytes > 0 && strings.HasPrefix(dir, "/dev/shm/") && !filesystemHasCapacity("/dev/shm", wantBytes) {
		newDir := filepath.Join(os.TempDir(), filepath.Base(dir))
		_ = os.MkdirAll(newDir, 0o700)
		s.hostKVCacheDir = newDir
		dir = newDir
	}
	s.cfgMu.Unlock()
	if dir != "" {
		return dir
	}
	d, _ := initHostKVCacheStoreDir(wantBytes)
	return d
}

// HostKVCacheBytes returns the active Host-RAM L2 KV-cache byte budget and whether
// an explicit override or OLLAMA_HOST_KV_CACHE_GB setting is active.
func (s *Scheduler) HostKVCacheBytes() (uint64, bool) {
	s.cfgMu.RLock()
	override := s.hostKVCacheBytesOverride
	s.cfgMu.RUnlock()
	if override != nil {
		return *override, true
	}
	raw := strings.TrimSpace(envconfig.HostKVCacheGB())
	if raw == "" {
		return 0, false
	}
	b, err := llm.ParseHostKVCacheBytes(raw)
	if err != nil {
		return 0, false
	}
	return b, true
}

func ValidateSplitMode(raw string) (string, error) {
	mode := strings.ToLower(strings.TrimSpace(raw))
	if mode == "" {
		return "auto", nil
	}
	switch mode {
	case "auto", "tp", "layer":
		return mode, nil
	default:
		return "", fmt.Errorf("invalid split_mode %q: must be one of \"auto\", \"tp\", or \"layer\"", raw)
	}
}

func effectiveRunnerSplitMode(gpuIDs []ml.DeviceID, configuredMode string) string {
	switch len(gpuIDs) {
	case 0:
		return "cpu"
	case 1:
		return "single"
	default:
		if strings.EqualFold(strings.TrimSpace(configuredMode), "layer") {
			return "layer"
		}
		return "tp"
	}
}

func (s *Scheduler) KVVRAMBudget() string {
	s.cfgMu.RLock()
	override := s.kvBudgetOverride
	s.cfgMu.RUnlock()
	if override != nil {
		return *override
	}
	return strings.TrimSpace(envconfig.KvVRAMBudget())
}

func (s *Scheduler) SplitMode() string {
	s.cfgMu.RLock()
	override := s.splitModeOverride
	s.cfgMu.RUnlock()
	if override != nil && *override != "" {
		return *override
	}
	if mode, err := ValidateSplitMode(envconfig.SplitMode()); err == nil {
		return mode
	}
	return "auto"
}

func (s *Scheduler) TensorSplit() string {
	s.cfgMu.RLock()
	override := s.tensorSplitOverride
	s.cfgMu.RUnlock()
	if override != nil {
		return *override
	}
	return strings.TrimSpace(envconfig.TensorSplit())
}

func (s *Scheduler) TPThresholdBytesOverride() (uint64, bool) {
	s.cfgMu.RLock()
	override := s.tpThresholdGBOverride
	s.cfgMu.RUnlock()
	if override != nil {
		if *override <= 0 {
			return 0, false
		}
		return uint64(*override * float64(format.GibiByte)), true
	}
	if raw := strings.TrimSpace(envconfig.TPThresholdGB()); raw != "" {
		if b, err := llm.ParseHostKVCacheBytes(raw); err == nil && b > 0 {
			return b, true
		}
	}
	return 0, false
}

func (s *Scheduler) CurrentAdminConfig() RuntimeAdminConfig {
	gpuOnly := s.gpuOnlyEnabled()
	s.cfgMu.RLock()
	maxRep := 0
	if s.maxReplicasOverride != nil {
		maxRep = *s.maxReplicasOverride
	} else {
		maxRep = int(envconfig.MaxReplicasPerModel())
	}
	s.cfgMu.RUnlock()
	kvBudget := s.KVVRAMBudget()
	splitMode := s.SplitMode()
	tensorSplit := s.TensorSplit()
	var tpThreshPtr *float64
	if b, ok := s.TPThresholdBytesOverride(); ok {
		gb := float64(b) / float64(format.GibiByte)
		tpThreshPtr = &gb
	}
	hostBytes, _ := s.HostKVCacheBytes()
	hostGB := float64(hostBytes) / float64(format.GibiByte)
	agingMS := int(s.AgingDeadline() / time.Millisecond)
	return RuntimeAdminConfig{
		GPUOnly:             &gpuOnly,
		MaxReplicasPerModel: &maxRep,
		KVVRAMBudget:        &kvBudget,
		SplitMode:           &splitMode,
		TensorSplit:         &tensorSplit,
		TPThresholdGB:       tpThreshPtr,
		HostKVCacheGB:       &hostGB,
		AgingDeadlineMS:     &agingMS,
	}
}

func (s *Scheduler) ApplyAdminConfig(update RuntimeAdminConfig) (RuntimeAdminConfig, error) {
	var validatedSplit *string
	if update.SplitMode != nil {
		mode, err := ValidateSplitMode(*update.SplitMode)
		if err != nil {
			return RuntimeAdminConfig{}, err
		}
		validatedSplit = &mode
	}
	var validatedTensorSplit *string
	if update.TensorSplit != nil {
		rawTS := strings.TrimSpace(*update.TensorSplit)
		if rawTS != "" {
			if _, err := llm.ParseTensorSplitWeights(rawTS); err != nil {
				return RuntimeAdminConfig{}, err
			}
		}
		validatedTensorSplit = &rawTS
	}
	var validatedTPThresh *float64
	if update.TPThresholdGB != nil {
		gb := *update.TPThresholdGB
		if math.IsNaN(gb) || math.IsInf(gb, 0) || gb < 0 {
			return RuntimeAdminConfig{}, fmt.Errorf("tp_threshold_gb must be a non-negative number")
		}
		validatedTPThresh = &gb
	}
	if update.MaxReplicasPerModel != nil && *update.MaxReplicasPerModel < 0 {
		return RuntimeAdminConfig{}, fmt.Errorf("max_replicas_per_model must be >= 0")
	}
	var validatedHostBytes *uint64
	if update.HostKVCacheGB != nil {
		gb := *update.HostKVCacheGB
		if math.IsNaN(gb) || math.IsInf(gb, 0) || gb < 0 {
			return RuntimeAdminConfig{}, fmt.Errorf("host_kv_cache_gb must be a non-negative number")
		}
		b := uint64(gb * float64(format.GibiByte))
		validatedHostBytes = &b
	}
	validatedAging, err := validateAgingDeadlineMS(update.AgingDeadlineMS)
	if err != nil {
		return RuntimeAdminConfig{}, err
	}

	s.cfgMu.Lock()
	if update.GPUOnly != nil {
		v := *update.GPUOnly
		s.gpuOnlyOverride = &v
	}
	if update.MaxReplicasPerModel != nil {
		v := *update.MaxReplicasPerModel
		s.maxReplicasOverride = &v
	}
	if update.KVVRAMBudget != nil {
		v := strings.TrimSpace(*update.KVVRAMBudget)
		s.kvBudgetOverride = &v
	}
	if validatedSplit != nil {
		v := *validatedSplit
		s.splitModeOverride = &v
	}
	if validatedTensorSplit != nil {
		v := *validatedTensorSplit
		s.tensorSplitOverride = &v
	}
	if validatedTPThresh != nil {
		v := *validatedTPThresh
		s.tpThresholdGBOverride = &v
	}
	if validatedHostBytes != nil {
		v := *validatedHostBytes
		s.hostKVCacheBytesOverride = &v
	}
	if validatedAging != nil {
		v := *validatedAging
		s.agingDeadlineOverride = &v
	}
	s.cfgMu.Unlock()

	s.notifySchedulerWake()
	return s.CurrentAdminConfig(), nil
}

func (s *Scheduler) ReloadFromServerConfig() {
	envconfig.ReloadServerConfig()
	gpuOnly, maxRep, kvBudget, splitMode, hostGB := envconfig.ServerRuntimeOverrides()
	tensorSplit, tpThresh := envconfig.ServerRuntimeOverridesExt()
	update := RuntimeAdminConfig{
		GPUOnly:             gpuOnly,
		MaxReplicasPerModel: maxRep,
		KVVRAMBudget:        kvBudget,
		SplitMode:           splitMode,
		TensorSplit:         tensorSplit,
		TPThresholdGB:       tpThresh,
		HostKVCacheGB:       hostGB,
	}
	if _, err := s.ApplyAdminConfig(update); err != nil {
		return
	}
}

func isLoopbackRemoteAddr(remoteAddr string) bool {
	host := strings.TrimSpace(remoteAddr)
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	host = strings.Trim(host, "[]")
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// --- Priority Wait Queue ---

type queuedWaiter struct {
	req        *LlmRequest
	stopCancel func() bool
}

func (s *Scheduler) notifySchedulerWake() {
	if s.wakeSchedCh == nil {
		return
	}
	select {
	case s.wakeSchedCh <- struct{}{}:
	default:
	}
}

func (s *Scheduler) QueuedRequestCount() int {
	s.waitMu.Lock()
	defer s.waitMu.Unlock()
	return len(s.waitQueue)
}

const staleRetrySupersedeMinAge = 5 * time.Second

func (s *Scheduler) enqueueWaiter(req *LlmRequest) {
	if req == nil {
		return
	}
	if req.ctx != nil && req.ctx.Err() != nil {
		if req.wasQueued {
			select {
			case req.errCh <- req.ctx.Err():
			default:
			}
		}
		return
	}
	req.wasQueued = true
	if req.enqueueSeq == 0 {
		req.enqueueSeq = s.enqueueSeq.Add(1)
	}
	if req.enqueuedAt.IsZero() {
		req.enqueuedAt = time.Now()
	}

	// Supersede stale duplicate retries from the same client sitting un-dispatched in waitQueue
	// (requiring strictly newer enqueueSeq and >= 5s arrival delta so simultaneous bursts and
	// re-parked requests never cancel legitimate waiters).
	var superseded []*LlmRequest
	if req.clientID != "" && req.requestDigest != 0 {
		reqModelKey := schedulerModelKey(req.model)
		s.waitMu.Lock()
		oldLen := len(s.waitQueue)
		kept := s.waitQueue[:0]
		for _, existing := range s.waitQueue {
			if existing != nil && existing.req != nil &&
				existing.req != req &&
				req.enqueueSeq > existing.req.enqueueSeq &&
				existing.req.clientID == req.clientID &&
				existing.req.requestDigest == req.requestDigest &&
				schedulerModelKey(existing.req.model) == reqModelKey &&
				(existing.req.ctx.Err() != nil || (req.isExplicitRetry && !req.enqueuedAt.IsZero() && !existing.req.enqueuedAt.IsZero() && req.enqueuedAt.Sub(existing.req.enqueuedAt) >= staleRetrySupersedeMinAge)) {
				if existing.stopCancel != nil {
					existing.stopCancel()
				}
				superseded = append(superseded, existing.req)
				continue
			}
			kept = append(kept, existing)
		}
		clear(s.waitQueue[len(kept):oldLen])
		s.waitQueue = kept
		s.waitMu.Unlock()
		for _, oldReq := range superseded {
			select {
			case oldReq.errCh <- context.Canceled:
			default:
			}
		}
	}

	w := &queuedWaiter{req: req}
	w.stopCancel = context.AfterFunc(req.ctx, func() {
		if s.removeWaiter(req) {
			select {
			case req.errCh <- req.ctx.Err():
			default:
			}
			s.notifySchedulerWake()
		}
	})

	s.waitMu.Lock()
	s.waitQueue = append(s.waitQueue, w)
	slices.SortFunc(s.waitQueue, compareQueuedWaiters)
	qDepth := len(s.waitQueue)
	s.waitMu.Unlock()

	if qDepth > 1 {
		slog.Info("job_queued",
			"id", req.reqID,
			"model", modelDisplayLabel(req.model),
			"client", req.clientIP,
			"endpoint", req.endpoint,
			"priority", priorityLabel(req.priority),
			"prompt_est_tokens", req.estimatedTokens,
			"queue_depth", qDepth,
		)
	}

	// Re-check in case context cancelled right before registration
	if req.ctx.Err() != nil {
		if s.removeWaiter(req) {
			select {
			case req.errCh <- req.ctx.Err():
			default:
			}
		}
	}
}

func compareQueuedWaiters(a, b *queuedWaiter) int {
	if a.req.priority != b.req.priority {
		// Higher priority first
		return cmp.Compare(b.req.priority, a.req.priority)
	}
	// FIFO within same priority
	return cmp.Compare(a.req.enqueueSeq, b.req.enqueueSeq)
}

func (s *Scheduler) removeWaiter(target *LlmRequest) bool {
	s.waitMu.Lock()
	defer s.waitMu.Unlock()
	for i, w := range s.waitQueue {
		if w.req == target {
			if w.stopCancel != nil {
				w.stopCancel()
			}
			s.waitQueue = slices.Delete(s.waitQueue, i, i+1)
			return true
		}
	}
	return false
}

func (s *Scheduler) orderedWaitQueueSnapshot() []*LlmRequest {
	return s.orderedWaitQueueSnapshotMode(false)
}

func (s *Scheduler) orderedWaitQueueSnapshotNonBlocking() []*LlmRequest {
	return s.orderedWaitQueueSnapshotMode(true)
}

func (s *Scheduler) orderedWaitQueueSnapshotMode(nonBlocking bool) []*LlmRequest {
	// Snapshot hot resident (unparked) model set without holding waitMu across loadedMu/refMu.
	s.loadedMu.Lock()
	allRunners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()

	hotResident := make(map[string]bool, len(allRunners))
	for _, r := range allRunners {
		if r == nil {
			continue
		}
		if nonBlocking {
			if !r.refMu.TryLock() {
				continue
			}
		} else {
			r.refMu.Lock()
		}
		isHot := !r.unloaded && !r.loading && (!r.vramLiveTelemetry || r.weightsParkedBytes == 0)
		mKey := r.modelKey
		r.refMu.Unlock()
		if isHot && mKey != "" {
			hotResident[mKey] = true
		}
	}

	agingDeadline := s.AgingDeadline()
	now := time.Now()

	s.waitMu.Lock()
	out := make([]*LlmRequest, len(s.waitQueue))
	for i, w := range s.waitQueue {
		out[i] = w.req
	}
	s.waitMu.Unlock()

	if len(out) <= 1 {
		return out
	}

	// Compute per-model oldest wait duration so that once a waiting model crosses agingDeadline,
	// ALL queued requests for that promoted model batch-drain together before swapping again.
	oldestEnqueued := make(map[string]time.Time, len(out))
	promotedModel := make(map[string]bool, len(out))
	for _, r := range out {
		if r == nil {
			continue
		}
		k := schedulerModelKey(r.model)
		ts := r.enqueuedAt
		if prev, ok := oldestEnqueued[k]; !ok || ts.Before(prev) {
			oldestEnqueued[k] = ts
		}
		if agingDeadline > 0 && !ts.IsZero() && now.Sub(ts) >= agingDeadline {
			promotedModel[k] = true
		}
	}

	slices.SortStableFunc(out, func(a, b *LlmRequest) int {
		ka := schedulerModelKey(a.model)
		kb := schedulerModelKey(b.model)

		// 1. Anti-starvation promotion: models that crossed agingDeadline jump ahead and batch together.
		pa := promotedModel[ka]
		pb := promotedModel[kb]
		if pa != pb {
			if pa {
				return -1
			}
			return 1
		}
		if pa && pb && ka != kb {
			return cmp.Compare(oldestEnqueued[ka].UnixNano(), oldestEnqueued[kb].UnixNano())
		}

		// 2. Work-conserving throughput affinity: drain models already hot & unparked in VRAM first.
		ha := hotResident[ka]
		hb := hotResident[kb]
		if ha != hb {
			if ha {
				return -1
			}
			return 1
		}

		// 3. Optional tie-breaker priority, then strict FIFO enqueueSeq.
		if a.priority != b.priority {
			return cmp.Compare(b.priority, a.priority)
		}
		return cmp.Compare(a.enqueueSeq, b.enqueueSeq)
	})

	return out
}

func (s *Scheduler) drainPendingToWaitQueue() int {
	drained := 0
	for {
		select {
		case req := <-s.pendingReqCh:
			s.enqueueWaiter(req)
			drained++
		default:
			return drained
		}
	}
}

func (s *Scheduler) armIdleRunnerExpirationLocked(runner *runnerRef, minGrace time.Duration) {
	dur := runner.sessionDuration
	if dur < minGrace {
		dur = minGrace
	}
	if dur <= 0 {
		slog.Debug("runner with zero duration has gone idle, expiring to unload", "runner", runner)
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		s.expiredCh <- runner
		return
	}
	if runner.expireTimer == nil {
		slog.Debug("runner with non-zero duration has gone idle, adding timer", "runner", runner, "duration", dur)
		runner.expireTimer = time.AfterFunc(dur, func() {
			slog.Debug("timer expired, expiring to unload", "runner", runner)
			runner.refMu.Lock()
			defer runner.refMu.Unlock()
			if runner.expireTimer != nil {
				runner.expireTimer.Stop()
				runner.expireTimer = nil
			}
			s.expiredCh <- runner
		})
	} else {
		slog.Debug("runner with non-zero duration has gone idle, resetting timer", "runner", runner, "duration", dur)
		runner.expireTimer.Reset(dur)
	}
	runner.expiresAt = time.Now().Add(dur)
}

func (s *Scheduler) hasCompatibleLiveWaiterForLoad(modelKey string, primaryNumCtx int, exclude *LlmRequest) bool {
	if modelKey == "" {
		return false
	}
	if s.drainPendingToWaitQueue() > 0 {
		s.notifySchedulerWake()
	}
	s.waitMu.Lock()
	defer s.waitMu.Unlock()
	for _, w := range s.waitQueue {
		if w == nil || w.req == nil || w.req == exclude {
			continue
		}
		if w.req.ctx == nil || w.req.ctx.Err() != nil {
			continue
		}
		if schedulerModelKey(w.req.model) != modelKey {
			continue
		}
		if !w.req.numCtxAuto && primaryNumCtx > 0 && w.req.opts.NumCtx > primaryNumCtx {
			continue
		}
		return true
	}
	return false
}

func (s *Scheduler) sharedModelLoadContext(primaryReq *LlmRequest) (context.Context, context.CancelFunc) {
	baseCtx := s.lifecycleCtx
	if baseCtx == nil {
		baseCtx = context.Background()
	}
	if primaryReq == nil || primaryReq.ctx == nil {
		return context.WithCancel(baseCtx)
	}
	modelKey := schedulerModelKey(primaryReq.model)
	primaryNumCtx := primaryReq.opts.NumCtx
	primaryCtx := primaryReq.ctx
	loadCtx, cancel := context.WithCancelCause(baseCtx)
	watcherDone := make(chan struct{})
	go func() {
		defer close(watcherDone)
		select {
		case <-loadCtx.Done():
			return
		case <-primaryCtx.Done():
		}
		if !s.hasCompatibleLiveWaiterForLoad(modelKey, primaryNumCtx, primaryReq) {
			cancel(primaryCtx.Err())
			return
		}
		slog.Info("initiating request canceled during model load; continuing load for queued live waiters", "model", modelKey)
		ticker := time.NewTicker(50 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-loadCtx.Done():
				return
			case <-ticker.C:
				if !s.hasCompatibleLiveWaiterForLoad(modelKey, primaryNumCtx, primaryReq) {
					cancel(primaryCtx.Err())
					return
				}
			}
		}
	}()
	return loadCtx, func() {
		cancel(nil)
		<-watcherDone
	}
}

// --- Multi-Replica Pool Management ---

func (s *Scheduler) allLoadedRunnersLocked() []*runnerRef {
	var total int
	for _, list := range s.loaded {
		total += len(list)
	}
	out := make([]*runnerRef, 0, total)
	for _, list := range s.loaded {
		out = append(out, list...)
	}
	return out
}

func (s *Scheduler) totalLoadedRunnersLocked() int {
	var total int
	for _, list := range s.loaded {
		total += len(list)
	}
	return total
}

func (s *Scheduler) LoadedReplicaCount(modelKey string) int {
	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	return len(s.loaded[modelKey])
}

func (s *Scheduler) addLoadedRunnerLocked(runner *runnerRef) {
	s.nextReplicaSeq++
	runner.replicaID = s.nextReplicaSeq
	runner.sched = s
	s.loaded[runner.modelKey] = append(s.loaded[runner.modelKey], runner)
}

func (s *Scheduler) removeLoadedRunnerLocked(target *runnerRef) bool {
	list := s.loaded[target.modelKey]
	for i, r := range list {
		if r == target {
			list = slices.Delete(list, i, i+1)
			if len(list) == 0 {
				delete(s.loaded, target.modelKey)
			} else {
				s.loaded[target.modelKey] = list
			}
			return true
		}
	}
	return false
}

func (s *Scheduler) findLoadedRunnerLocked(target *runnerRef) *runnerRef {
	for _, r := range s.loaded[target.modelKey] {
		if r == target {
			return r
		}
	}
	return nil
}

func (s *Scheduler) occupiedGPUsForModelLocked(modelKey string) map[ml.DeviceID]bool {
	used := make(map[ml.DeviceID]bool)
	for _, r := range s.loaded[modelKey] {
		for _, id := range r.gpus {
			used[id] = true
		}
	}
	return used
}

func (s *Scheduler) effectiveMaxReplicas(gpuCount int) int {
	s.cfgMu.RLock()
	override := s.maxReplicasOverride
	s.cfgMu.RUnlock()
	if override != nil && *override > 0 {
		return *override
	}
	if envMax := int(envconfig.MaxReplicasPerModel()); envMax > 0 {
		return envMax
	}
	if gpuCount <= 1 {
		return 1
	}
	return gpuCount
}

func (runner *runnerRef) activeLoadLocked() uint {
	return runner.refCount + runner.inFlightPending
}

func (runner *runnerRef) isIdleLocked() bool {
	return !runner.loading && runner.refCount == 0 && runner.inFlightPending == 0
}

// tryAcquireIdleReplica checks if any currently loaded replica for modelKey is idle
// and compatible with req. If found, it atomically claims it and dispatches req.
func (s *Scheduler) tryAcquireIdleReplica(ctx context.Context, req *LlmRequest) bool {
	key := schedulerModelKey(req.model)
	s.loadedMu.Lock()
	replicas := slices.Clone(s.loaded[key])
	s.loadedMu.Unlock()

	var candidates []*runnerRef
	for _, r := range replicas {
		r.refMu.Lock()
		idle := r.isIdleLocked()
		r.refMu.Unlock()
		if !idle {
			continue
		}
		if r.needsReload(ctx, req) {
			continue
		}
		candidates = append(candidates, r)
	}
	if len(candidates) == 0 {
		return false
	}

	best := selectBestReplica(candidates, req, true)
	if best == nil {
		return false
	}
	if err := s.wakeParkedRunnerIfNeeded(ctx, best); err != nil {
		return false
	}
	return req.tryUseIdleRunner(best, s.finishedReqCh)
}

func selectBestReplica(candidates []*runnerRef, req *LlmRequest, requireIdle bool) *runnerRef {
	var best *runnerRef
	bestCostMS := math.Inf(1)
	bestPrefix := -1
	bestFreeKV := -1
	bestInFlight := int(^uint(0) >> 1)

	totalReqTokens := max(req.estimatedTokens, len(req.prefixHashes)*(prefixHashChunkBytes/3))

	for _, r := range candidates {
		r.refMu.Lock()
		inFlight := int(r.activeLoadLocked())
		idle := r.isIdleLocked()
		freeKV := r.admissibleFreeKVTokensLocked()
		slotOK := r.numParallel <= 0 || inFlight < r.numParallel
		// Never block a single request when the runner is completely idle (inFlight == 0) so
		// llama-server can validate exact tokenized length without risking a queue deadlock.
		if !idle && r.kvLiveTelemetry {
			needTokens := max(req.estimatedTokens, 16)
			slotOK = slotOK && freeKV >= needTokens
		}
		prefixMatch := r.prefixMatchScoreLocked(req.prefixHashes)
		parkedBytes := r.weightsParkedBytes
		capOK := !r.loading && slotOK && parkedBytes == 0
		hasHostL2 := r.kvL2CachedBytes > 0 || r.kvL2HitTokens > 0
		kvBPT := r.effectiveKVBytesPerTokenLocked()
		pcieRate := r.effectivePCIeBytesPerMSLocked()
		r.refMu.Unlock()

		if requireIdle && !idle {
			continue
		}
		if !requireIdle && !capOK {
			continue
		}

		// Estimate time-to-first-token cost (ms): weight unpark H2D DMA + missing-prefix L2/recompute + queue load.
		unparkMS := float64(parkedBytes) / pcieRate
		matchedTokens := min(totalReqTokens, prefixMatch*(prefixHashChunkBytes/3))
		missingTokens := max(totalReqTokens-matchedTokens, 0)
		prefixCostMS := estimatePrefixRestoreOrRecomputeMSWithRates(missingTokens, hasHostL2, kvBPT, pcieRate)
		costMS := unparkMS + prefixCostMS + float64(inFlight)*25.0

		better := false
		if best == nil {
			better = true
		} else if math.Abs(costMS-bestCostMS) > 1e-6 {
			better = costMS < bestCostMS
		} else if prefixMatch != bestPrefix {
			better = prefixMatch > bestPrefix
		} else if freeKV != bestFreeKV {
			better = freeKV > bestFreeKV
		} else if inFlight != bestInFlight {
			better = inFlight < bestInFlight
		}
		if better {
			best = r
			bestCostMS = costMS
			bestPrefix = prefixMatch
			bestFreeKV = freeKV
			bestInFlight = inFlight
		}
	}
	return best
}

func (runner *runnerRef) prefixMatchScoreLocked(reqHashes []uint64) int {
	if len(reqHashes) == 0 || len(runner.prefixSet) == 0 {
		return 0
	}
	matched := 0
	for _, h := range reqHashes {
		if runner.prefixSet[h] {
			matched++
		} else {
			break
		}
	}
	return matched
}

func (runner *runnerRef) recordPrefixHashesLocked(hashes []uint64) {
	if len(hashes) == 0 {
		return
	}
	if runner.prefixSet == nil {
		runner.prefixSet = make(map[uint64]bool, 256)
	}
	const maxPrefixEntries = 512
	for _, h := range hashes {
		if runner.prefixSet[h] {
			continue
		}
		if len(runner.prefixOrder) >= maxPrefixEntries {
			evict := runner.prefixOrder[0]
			runner.prefixOrder = runner.prefixOrder[1:]
			delete(runner.prefixSet, evict)
		}
		runner.prefixSet[h] = true
		runner.prefixOrder = append(runner.prefixOrder, h)
	}
}

const (
	DefaultPagedAutoParallelSlots = 16
	MaxVMMAutoParallelSlots       = 256
	baseAutoFitRuntimeScratch     = 576 * format.MebiByte
	multimodalComputeReserve      = 256 * format.MebiByte
	mtpSpeculativeComputeReserve  = 192 * format.MebiByte
)

// predictVMMBootVRAMWithFA estimates the actual physical GPU VRAM mapped at startup on a VMM-capable
// discrete GPU (weights + initial 2048 KV tokens + 1 recurrent RS slot; lazy mmproj is deferred).
func predictVMMBootVRAMWithFA(m *Model, f *gguf.Model, initialKVTokens int, flashAttn ml.FlashAttentionType) uint64 {
	predicted := llm.PredictServerVRAMForParallelWithFA(m.ModelPath, f, initialKVTokens, 1, flashAttn)
	if !envconfig.LazyMMProj() && len(m.ProjectorPaths) > 0 && m.ProjectorPaths[0] != m.ModelPath {
		predicted += modelFileSize(m.ProjectorPaths...)
	}
	return predicted
}

func predictModelVRAM(m *Model, f *gguf.Model, predictedCtx int, numParallel int) uint64 {
	return predictModelVRAMWithFA(m, f, predictedCtx, numParallel, ml.FlashAttentionEnabled)
}

func predictModelVRAMWithFA(m *Model, f *gguf.Model, predictedCtx int, numParallel int, flashAttn ml.FlashAttentionType) uint64 {
	predicted := llm.PredictServerVRAMForParallelWithFA(m.ModelPath, f, predictedCtx, numParallel, flashAttn)
	if len(m.ProjectorPaths) > 0 && m.ProjectorPaths[0] != m.ModelPath {
		predicted += modelFileSize(m.ProjectorPaths...)
	}
	return predicted
}

// autoFitRuntimeReserve returns the GPU VRAM cushion reserved for dynamic forward-pass scratch
// pools, multimodal vision encoder compute headroom (preserved so lazy mmproj can load on demand
// without OOMing full contexts), and built-in MTP draft compute buffers.
func autoFitRuntimeReserve(m *Model, f *gguf.Model, batchMemory uint64) uint64 {
	reserve := uint64(baseAutoFitRuntimeScratch)
	if (m != nil && len(m.ProjectorPaths) > 0) || (f != nil && len(f.Tensors().Items("v.")) > 0) {
		reserve += multimodalComputeReserve
	}
	if llm.EffectiveNextNPredictLayers(f) > 0 {
		reserve += mtpSpeculativeComputeReserve
	}
	if reserve > batchMemory {
		return reserve - batchMemory
	}
	return 0
}

// capAutoParallelSlotsForVRAM caps automatic parallel slot count (when OLLAMA_NUM_PARALLEL is unset/0)
// so per-slot FP32 recurrent state buffers on hybrid/SSM/DeltaNet models never overflow GPU VRAM
// or starve runtime forward-pass compute scratch buffers.
// Pure-attention transformers return currentParallel unchanged because unified paged KV is slot-invariant.
func capAutoParallelSlotsForVRAM(m *Model, f *gguf.Model, predictedCtx int, batchMemory uint64, currentParallel int, capBytes uint64) int {
	return capAutoParallelSlotsForVRAMWithFA(m, f, predictedCtx, batchMemory, currentParallel, capBytes, ml.FlashAttentionEnabled)
}

func capAutoParallelSlotsForVRAMWithFA(m *Model, f *gguf.Model, predictedCtx int, batchMemory uint64, currentParallel int, capBytes uint64, flashAttn ml.FlashAttentionType) int {
	if currentParallel <= 1 || capBytes == 0 || f == nil {
		return max(currentParallel, 1)
	}
	perSlot := llm.ComputeRecurrentBytesPerSlot(f)
	if perSlot == 0 {
		return currentParallel
	}
	oneSlot := predictModelVRAMWithFA(m, f, predictedCtx, 1, flashAttn) + batchMemory
	reserve := autoFitRuntimeReserve(m, f, batchMemory)
	if capBytes <= oneSlot+reserve {
		return 1
	}
	effectiveCap := capBytes - reserve
	extra := (effectiveCap - oneSlot) / perSlot
	if extra >= uint64(currentParallel-1) {
		return currentParallel
	}
	return max(1+int(extra), 1)
}

// maxFittingPagedKVTokens computes the largest 16-token-aligned KV pool that fits within capBytes
// after subtracting runtime forward-pass scratch reserves, non-KV model weights, projectors,
// recurrent slots, and batch scratch buffers.
func maxFittingPagedKVTokens(m *Model, f *gguf.Model, numParallel int, batchMemory uint64, capBytes uint64) int {
	return maxFittingPagedKVTokensWithFA(m, f, numParallel, batchMemory, capBytes, ml.FlashAttentionEnabled)
}

func maxFittingPagedKVTokensWithFA(m *Model, f *gguf.Model, numParallel int, batchMemory uint64, capBytes uint64, flashAttn ml.FlashAttentionType) int {
	if f == nil || capBytes == 0 {
		return 0
	}
	reserve := autoFitRuntimeReserve(m, f, batchMemory)
	if capBytes <= reserve {
		return 0
	}
	safeCap := capBytes - reserve
	nonKV := predictModelVRAMWithFA(m, f, 0, numParallel, flashAttn) + batchMemory
	if safeCap <= nonKV {
		return 0
	}
	bytesPerTok := llm.ComputeKVBytesPerToken(f, llm.EffectiveKVCacheType(f, flashAttn))
	if bytesPerTok == 0 {
		return 0
	}
	rawUint := (safeCap - nonKV) / bytesPerTok
	if trainCtx := f.KV().ContextLength(); trainCtx > 0 && rawUint > trainCtx {
		rawUint = trainCtx
	}
	if rawUint > math.MaxInt32 {
		rawUint = math.MaxInt32
	}
	rawTokens := int(rawUint)
	aligned := (rawTokens / llm.PagedKVBlockSize) * llm.PagedKVBlockSize
	if aligned < llm.PagedKVBlockSize {
		return 0
	}
	return aligned
}

func (s *Scheduler) resolvePagedKVPoolTokens(numCtx int, f *gguf.Model, gpus []ml.DeviceInfo, kvParallelScale int, completion bool) int {
	return s.resolvePagedKVPoolTokensDynamic(numCtx, f, gpus, kvParallelScale, completion, false)
}

func (s *Scheduler) resolvePagedKVPoolTokensDynamic(numCtx int, f *gguf.Model, gpus []ml.DeviceInfo, kvParallelScale int, completion bool, vmmAutoExpand bool) int {
	if !completion {
		return effectiveLlamaServerContext(numCtx, f, max(kvParallelScale, 1))
	}
	singleCtx := effectiveModelContext(numCtx, f)
	scaledCtx := effectiveLlamaServerContext(numCtx, f, max(kvParallelScale, 1))
	var base int
	if vmmAutoExpand {
		base = llm.AlignPagedKVTokens(singleCtx)
	} else {
		// Unified block-paged KV (--kv-unified + Host-RAM L2) dynamically shares one pool across all slots;
		// scale small per-slot contexts up to at most 64K rather than multiplying 64K * N into 256K+ VRAM bloat.
		base = llm.AlignPagedKVTokens(min(scaledCtx, max(singleCtx, 65536)))
	}
	if budget := s.KVVRAMBudget(); budget != "" && f != nil {
		if budgetBytes, ok := llm.ParseKVVRAMBudgetBytes(budget, gpus); ok && budgetBytes > 0 {
			kvType := llm.EffectiveKVCacheType(f, llm.LlamaServerFlashAttention(gpus))
			if budgeted := llm.ComputePagedKVTokensFromBudget(f, kvType, budgetBytes, singleCtx); budgeted > 0 {
				return budgeted
			}
		}
	}
	return base
}

func (s *Scheduler) effectiveSplitWeightsForGPUs(gpus []ml.DeviceInfo) []float64 {
	if len(gpus) <= 1 {
		return nil
	}
	if raw := s.TensorSplit(); raw != "" {
		if parsed, err := llm.ParseTensorSplitWeights(raw); err == nil && len(parsed) == len(gpus) {
			return parsed
		}
	}
	// Check whether GPUs have heterogeneous total VRAM (>10% difference); if so, weight proportionally.
	var minMem, maxMem uint64
	for _, g := range gpus {
		usable := g.TotalMemory
		if minM := g.MinimumMemory(); usable > minM {
			usable -= minM
		}
		if usable == 0 {
			continue
		}
		if minMem == 0 || usable < minMem {
			minMem = usable
		}
		if usable > maxMem {
			maxMem = usable
		}
	}
	if minMem > 0 && maxMem > minMem*11/10 {
		weights := make([]float64, len(gpus))
		for i, g := range gpus {
			usable := g.TotalMemory
			if minM := g.MinimumMemory(); usable > minM {
				usable -= minM
			}
			weights[i] = math.Max(1.0, math.Round(float64(usable)/float64(format.GibiByte)*10)/10)
		}
		return weights
	}
	return nil
}

// autoMultiGPUSplitThresholdBytes computes model weight threshold X above which multi-GPU
// Tensor Parallelism beats single-GPU placement on both single-stream latency and per-card KV headroom.
func (s *Scheduler) autoMultiGPUSplitThresholdBytes(f *gguf.Model, group []ml.DeviceInfo) uint64 {
	if override, ok := s.TPThresholdBytesOverride(); ok && override > 0 {
		return override
	}
	nLayers := uint64(32)
	if f != nil && f.KV().BlockCount() > 0 {
		nLayers = f.KV().BlockCount()
	}
	// 2 AllReduces per layer at ~15us PCIe sync latency, ~1.05 MiB/us HBM2 sustained bandwidth,
	// requiring >= 1.35x speedup: W >= 4.15 * (2 * L * 15) * 1.05 MiB.
	latencyCrossover := uint64(float64(2*nLayers*15) * 4.15 * 1.05 * float64(format.MebiByte))
	var minCardTotal uint64
	for _, g := range group {
		if g.TotalMemory > 0 && (minCardTotal == 0 || g.TotalMemory < minCardTotal) {
			minCardTotal = g.TotalMemory
		}
	}
	// Preserve multi-request 2.0x data-parallel throughput on models that comfortably leave >= 60% of a single card free.
	capacityFloor := minCardTotal * 40 / 100
	return max(latencyCrossover, capacityFloor)
}

func (s *Scheduler) selectDynamicModelPlacement(
	systemInfo ml.SystemInfo,
	gpus []ml.DeviceInfo,
	f *gguf.Model,
	modelWeightsBytes uint64,
	minBootBytes uint64,
	opts api.Options,
	completion bool,
) ([]ml.DeviceInfo, api.Options) {
	if len(gpus) <= 1 || opts.NumGPU == 0 || opts.MainGPU != nil {
		return selectLlamaServerPlacement(systemInfo, gpus, minBootBytes, opts)
	}
	if envconfig.SchedSpread() {
		return selectLlamaServerPlacement(systemInfo, gpus, minBootBytes, opts)
	}
	splitCfg := s.SplitMode()
	groups := ml.ByLibrary(gpus)
	if len(groups) == 0 {
		return gpus, opts
	}
	bestGroup := bestGPUGroupByAvailableMemory(systemInfo, groups)
	if len(bestGroup) <= 1 {
		return selectLlamaServerPlacement(systemInfo, gpus, minBootBytes, opts)
	}

	// Explicit split_mode="tp" or "layer" (or heavy completion model >= X) distributes across GPUs;
	// small / embedding models (< X) that fit on 1 GPU pick the single GPU with highest free VRAM!
	thresholdX := s.autoMultiGPUSplitThresholdBytes(f, bestGroup)
	wantMultiGPU := (completion && (splitCfg == "tp" || splitCfg == "layer")) ||
		(completion && thresholdX > 0 && modelWeightsBytes >= thresholdX)

	if !wantMultiGPU {
		if gpu, _, ok := bestSingleGPUFit(systemInfo, groups, minBootBytes); ok {
			return singleLlamaServerGPUPlacement(gpu, opts)
		}
		// Does not currently fit in free space on a single GPU; check if any single GPU's TOTAL capacity can hold it
		// (so Tier 1-4 reclamation on that GPU can make room without unnecessarily paying multi-GPU ROCm context tax).
		for _, grp := range groups {
			for _, g := range grp {
				usableTotal := g.TotalMemory
				if minM := g.MinimumMemory(); usableTotal > minM {
					usableTotal -= minM
				}
				if !g.Integrated && minBootBytes <= usableTotal {
					return singleLlamaServerGPUPlacement(g, opts)
				}
			}
		}
	}

	// Multi-GPU placement: pick minimum subset of GPUs (2, 4, ..., len(bestGroup)) where per-card weight shard <= 50% of card VRAM (or all GPUs if needed).
	if raw := s.TensorSplit(); raw != "" {
		if parsed, err := llm.ParseTensorSplitWeights(raw); err == nil && len(parsed) == len(bestGroup) {
			return bestGroup, opts
		}
	}
	sorted := slices.Clone(bestGroup)
	slices.SortFunc(sorted, func(a, b ml.DeviceInfo) int {
		availA := availableMemoryForGPU(systemInfo, a)
		availB := availableMemoryForGPU(systemInfo, b)
		return cmp.Compare(availB, availA)
	})
	for k := 2; k < len(sorted); k *= 2 {
		cand := sorted[:k]
		_, subTotal, _ := usableGPUVRAM(systemInfo, cand)
		if minBootBytes <= subTotal && modelWeightsBytes <= subTotal/2 {
			return cand, opts
		}
	}
	return bestGroup, opts
}

func (runner *runnerRef) applyKVPagedStatsLocked(st llm.KVPagedStats) {
	if !st.Paged || st.TotalTokens <= 0 {
		return
	}
	runner.kvTotalTokens = st.TotalTokens
	runner.kvFreeTokens = st.FreeTokens
	runner.kvUsedTokens = st.UsedTokens
	runner.kvRadixCachedTokens = st.RadixCachedPages * max(st.PageSize, llm.PagedKVBlockSize)
	runner.kvRadixHitTokens = st.RadixHitTokens
	runner.kvL2HitTokens = st.L2HitTokens
	runner.kvL2CachedBytes = st.L2CachedBytes
	runner.kvLiveTelemetry = true
	runner.kvFreeAuthoritative = true
}

func (runner *runnerRef) refreshKVTelemetry(ctx context.Context) {
	if runner == nil {
		return
	}
	runner.refMu.Lock()
	srv := runner.llama
	loading := runner.loading
	unloaded := runner.unloaded
	runner.refMu.Unlock()

	if loading || unloaded || srv == nil {
		return
	}
	provider, ok := srv.(llm.KVPagedStatsProvider)
	if !ok {
		return
	}
	st, valid := provider.FetchKVPagedStats(ctx)
	if !valid {
		return
	}
	runner.refMu.Lock()
	if !runner.unloaded {
		runner.applyKVPagedStatsLocked(st)
	}
	runner.refMu.Unlock()
}

func (runner *runnerRef) tryRefreshKVTelemetry(ctx context.Context) {
	if runner == nil || !runner.refMu.TryLock() {
		return
	}
	srv := runner.llama
	loading := runner.loading
	unloaded := runner.unloaded
	runner.refMu.Unlock()

	if loading || unloaded || srv == nil {
		return
	}
	provider, ok := srv.(llm.KVPagedStatsProvider)
	if !ok {
		return
	}
	st, valid := provider.FetchKVPagedStats(ctx)
	if !valid || !runner.refMu.TryLock() {
		return
	}
	if !runner.unloaded {
		runner.applyKVPagedStatsLocked(st)
	}
	runner.refMu.Unlock()
}

func (runner *runnerRef) totalKVTokensLocked() int {
	if runner.kvTotalTokens > 0 {
		return runner.kvTotalTokens
	}
	if runner.Options != nil && runner.Options.NumCtx > 0 {
		return runner.Options.NumCtx * max(runner.numParallel, 1)
	}
	return 0
}

func (runner *runnerRef) reserveKVForRequestLocked(req *LlmRequest) {
	if req == nil || req.reservedKVTokens > 0 {
		return
	}
	est := max(req.estimatedTokens, 16)
	if total := runner.totalKVTokensLocked(); total > 0 && est > total {
		est = total
	}
	req.reservedKVTokens = est
	runner.kvReservedTokens += est
}

func (runner *runnerRef) releaseKVForRequestLocked(req *LlmRequest) {
	if req == nil || req.reservedKVTokens <= 0 {
		return
	}
	if runner.kvReservedTokens >= req.reservedKVTokens {
		runner.kvReservedTokens -= req.reservedKVTokens
	} else {
		runner.kvReservedTokens = 0
	}
	req.reservedKVTokens = 0
}

func (runner *runnerRef) admissibleFreeKVTokensLocked() int {
	liveFree := runner.freeKVTokensLocked()
	total := runner.totalKVTokensLocked()
	if total <= 0 || runner.kvReservedTokens <= 0 {
		return liveFree
	}
	reservedCap := max(total-runner.kvReservedTokens, 0)
	if runner.kvFreeAuthoritative {
		unmaterializedReserved := max(runner.kvReservedTokens-runner.kvUsedTokens, 0)
		return min(max(liveFree-unmaterializedReserved, 0), reservedCap)
	}
	return min(liveFree, reservedCap)
}

func (runner *runnerRef) freeKVTokensLocked() int {
	total := runner.totalKVTokensLocked()
	if total <= 0 {
		return 0
	}
	if runner.kvFreeAuthoritative || (runner.kvLiveTelemetry && (runner.kvFreeTokens > 0 || runner.kvUsedTokens >= total)) {
		if runner.kvFreeTokens >= total {
			return total
		}
		return max(runner.kvFreeTokens, 0)
	}
	if runner.kvUsedTokens > 0 || runner.kvLiveTelemetry {
		if runner.kvUsedTokens >= total {
			return 0
		}
		return total - runner.kvUsedTokens
	}
	perSlot := total / max(runner.numParallel, 1)
	used := int(runner.activeLoadLocked()) * perSlot
	if used >= total {
		return 0
	}
	return total - used
}

// filterUnusedGPUsForReplica returns GPUs that do not already host a replica of modelKey.
func filterUnusedGPUsForReplica(gpus []ml.DeviceInfo, occupied map[ml.DeviceID]bool) []ml.DeviceInfo {
	if len(occupied) == 0 {
		return gpus
	}
	out := make([]ml.DeviceInfo, 0, len(gpus))
	for _, g := range gpus {
		if strings.EqualFold(g.Library, "cpu") {
			continue
		}
		if !occupied[g.DeviceID] {
			out = append(out, g)
		}
	}
	return out
}

// canSpawnSingleGPUReplica checks if the model can fit on a single GPU not already occupied
// by this model (either immediately in free VRAM or after evicting idle runners on another GPU).
func (s *Scheduler) canSpawnSingleGPUReplica(req *LlmRequest, systemInfo ml.SystemInfo, freeGPUs []ml.DeviceInfo, rawGPUs []ml.DeviceInfo, occupied map[ml.DeviceID]bool) (canFitNow bool, canFitAfterIdleEvict bool) {
	if req.model.IsMLX() || req.opts.NumGPU == 0 {
		return false, false
	}
	f, err := llm.LoadModel(req.model.ModelPath, 1024, req.model.ModelShardPaths...)
	if err != nil {
		return false, false
	}
	completion := req.model.CheckCapabilities(model.CapabilityCompletion) == nil
	rawParallel := int(s.numParallelSetting())
	minSlots := max(rawParallel, 1)
	if !completion {
		minSlots = 1
	}
	predictedCtx := s.resolvePagedKVPoolTokens(req.opts.NumCtx, f, freeGPUs, 1, completion)
	predicted := predictModelVRAMWithFA(req.model, f, predictedCtx, minSlots, llm.LlamaServerFlashAttention(freeGPUs))
	gpuOnly := s.gpuOnlyEnabled()

	unusedFree := filterUnusedGPUsForReplica(freeGPUs, occupied)
	for _, g := range unusedFree {
		if singleGPUFitsModel(systemInfo, g, predicted, gpuOnly) {
			return true, false
		}
	}

	s.loadedMu.Lock()
	idleVRAMByGPU := make(map[ml.DeviceID]uint64)
	for key, list := range s.loaded {
		if key == schedulerModelKey(req.model) {
			continue
		}
		for _, r := range list {
			if r.refMu.TryLock() {
				if r.isIdleLocked() {
					for devID, res := range r.reservedVRAM {
						v := res
						if r.llama != nil {
							if actual := r.llama.VRAMByGPU(devID); actual > v {
								v = actual
							}
						}
						idleVRAMByGPU[devID] += v
					}
					if r.llama != nil {
						for _, g := range rawGPUs {
							if v := r.llama.VRAMByGPU(g.DeviceID); v > r.reservedVRAM[g.DeviceID] {
								idleVRAMByGPU[g.DeviceID] += v - r.reservedVRAM[g.DeviceID]
							}
						}
					}
				}
				r.refMu.Unlock()
			}
		}
	}
	s.loadedMu.Unlock()

	for _, g := range unusedFree {
		reclaim := idleVRAMByGPU[g.DeviceID]
		if reclaim == 0 {
			continue
		}
		cand := g
		cand.FreeMemory = min(cand.TotalMemory, cand.FreeMemory+reclaim)
		if singleGPUFitsModel(systemInfo, cand, predicted, gpuOnly) {
			return false, true
		}
	}
	return false, false
}

func singleGPUFitsModel(systemInfo ml.SystemInfo, gpu ml.DeviceInfo, predicted uint64, gpuOnly bool) bool {
	if gpuOnly {
		free, total, count := usableGPUVRAM(systemInfo, []ml.DeviceInfo{gpu})
		return count == 1 && predicted <= total && predicted <= free
	}
	avail := availableMemoryForGPU(systemInfo, gpu)
	return predicted > 0 && predicted <= avail*80/100
}

func (s *Scheduler) numParallelSetting() uint {
	return envconfig.NumParallel()
}
