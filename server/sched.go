package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"os"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
)

type LlmRequest struct {
	ctx             context.Context //nolint:containedctx
	model           *Model
	opts            api.Options
	sessionDuration *api.Duration
	successCh       chan *runnerRef
	errCh           chan error
	schedAttempts   uint

	// oomRetryAttempted is set after a llama-server load crash triggers an
	// evict-all-and-retry. Prevents infinite retry on persistent load failures.
	oomRetryAttempted bool

	// numCtxAuto is true when NumCtx came from Ollama's automatic VRAM-tier
	// default rather than explicit request, model, or environment config.
	numCtxAuto bool

	// numCtxFromEnv is true when NumCtx was inherited from OLLAMA_CONTEXT_LENGTH
	// rather than explicitly set on the request or Modelfile.
	numCtxFromEnv bool

	// numBatchAuto is true when NumBatch came from Ollama's default options
	// rather than an explicit request or model option.
	numBatchAuto bool

	// useMMapAuto is true when UseMMap was derived by the scheduler rather than
	// explicitly requested.
	useMMapAuto bool

	shift *bool

	assignedRunner      *runnerRef
	spawningReplica     bool
	vmmReclaimAttempted bool
	vmmRequiredDeficit  uint64
	reqID               string
	clientIP            string
	endpoint            string
	originMeta          *requestOriginMeta
	clientID            string
	requestDigest       uint64
	isExplicitRetry     bool
	prefixHashes        []uint64
	estimatedTokens     int
	reservedKVTokens    int
	priority            int
	enqueueSeq          uint64
	wasQueued           bool
	enqueuedAt          time.Time
	startedAt           time.Time
}

type Scheduler struct {
	pendingReqCh  chan *LlmRequest
	finishedReqCh chan *LlmRequest
	expiredCh     chan *runnerRef
	unloadedCh    chan any
	cachePruneCh  chan struct{}
	wakeSchedCh   chan struct{}
	lifecycleCtx  context.Context //nolint:containedctx

	waitMu              sync.Mutex
	waitQueue           []*queuedWaiter
	enqueueSeq          atomic.Uint64
	completedLoopActive atomic.Bool
	lastKnownGPUCount   atomic.Int32

	jobsMu     sync.Mutex
	activeJobs map[*LlmRequest]*activeJobEntry
	reqIDSeq   atomic.Uint64

	// loadedMu protects loaded, nextReplicaSeq, and activeLoading
	loadedMu       sync.Mutex
	nextReplicaSeq int

	cfgMu                    sync.RWMutex
	gpuOnlyOverride          *bool
	maxReplicasOverride      *int
	kvBudgetOverride         *string
	splitModeOverride        *string
	tensorSplitOverride      *string
	tpThresholdGBOverride    *float64
	hostKVCacheBytesOverride *uint64
	agingDeadlineOverride    *time.Duration
	hostKVCacheDir           string
	ownsHostKVCacheDir       bool

	// activeLoading is the model that we are currently working on loading,
	// including by evicting one or more other models. We can only load
	// one model at a time but new requests to models that already loaded can
	// happen in parallel
	activeLoading          llm.LlamaServer
	activeLoadingSplitMode string
	loaded        map[string][]*runnerRef

	loadFn          func(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool
	newServerFn     func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error)
	getGpuFn        func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo
	getSystemInfoFn func() ml.SystemInfo
	waitForRecovery time.Duration
}

// loadedModelsForName returns models still owned by loaded runners. The models
// are read-only after resolution, so callers may use them after releasing
// loadedMu even if a runner unloads in the meantime.
func (s *Scheduler) loadedModelsForName(name model.Name, requestedRunner string) []*Model {
	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()

	var models []*Model
	seen := make(map[*Model]bool, len(runners))
	for _, runner := range runners {
		m := runner.model.Load()
		if m == nil || seen[m] || !model.ParseName(m.Name).EqualFold(name) {
			continue
		}
		if requestedRunner == "" {
			// A single manifest has no alternate runner to select. For a list,
			// an explicit lower-preference runner may differ from the default.
			singleManifest := m.Digest != "" && m.ManifestDigest == m.Digest
			if m.runnerSelection != "" && !singleManifest && !manifest.IsTopRunnerPreference(m.Runner) {
				continue
			}
		} else if m.Runner != requestedRunner && m.runnerSelection != requestedRunner {
			continue
		}
		seen[m] = true
		models = append(models, m)
	}
	return models
}

// Default automatic value for number of models we allow per GPU
// Model will still need to fit in VRAM, but loading many small models
// on a large GPU can cause stalling
var defaultModelsPerGPU = 3

var ErrMaxQueue = errors.New("server busy, please try again.  maximum pending requests exceeded")

func (s *Scheduler) gpuOnlyEnabled() bool {
	s.cfgMu.RLock()
	override := s.gpuOnlyOverride
	s.cfgMu.RUnlock()
	if override != nil {
		return *override
	}
	return envconfig.GpuOnly()
}

func (s *Scheduler) SetGPUOnly(enabled bool) {
	s.cfgMu.Lock()
	v := enabled
	s.gpuOnlyOverride = &v
	s.cfgMu.Unlock()
}

func usableGPUVRAM(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo) (freeVRAM, totalVRAM uint64, gpuCount int) {
	overhead := envconfig.GpuOverhead()
	for _, gpu := range gpus {
		if strings.EqualFold(gpu.Library, "cpu") {
			continue
		}
		gpuCount++
		reserve := overhead + gpu.MinimumMemory()
		devFree := availableMemoryForGPU(systemInfo, gpu)
		if devFree > reserve {
			freeVRAM += devFree - reserve
		}
		if gpu.TotalMemory > reserve {
			totalVRAM += gpu.TotalMemory - reserve
		}
	}
	return freeVRAM, totalVRAM, gpuCount
}

func newGPUOnlyVRAMError(statusCode int, reason string, required, available, total uint64) error {
	return api.StatusError{
		StatusCode: statusCode,
		ErrorMessage: fmt.Sprintf(
			"OLLAMA_GPU_ONLY: %s (required VRAM: %s [%d B], available GPU VRAM: %s [%d B], total usable GPU VRAM: %s [%d B])",
			reason,
			format.HumanBytes2(required), required,
			format.HumanBytes2(available), available,
			format.HumanBytes2(total), total,
		),
	}
}

func (s *Scheduler) hasIdleLoadedRunnerLocked() bool {
	for _, r := range s.allLoadedRunnersLocked() {
		if r.refMu.TryLock() {
			idle := r.isIdleLocked()
			r.refMu.Unlock()
			if idle {
				return true
			}
		}
	}
	return false
}

func InitScheduler(ctx context.Context) *Scheduler {
	maxQueue := envconfig.MaxQueue()
	hostDir, ownsDir := initHostKVCacheStoreDir()
	sched := &Scheduler{
		pendingReqCh:       make(chan *LlmRequest, maxQueue),
		finishedReqCh:      make(chan *LlmRequest, maxQueue),
		expiredCh:          make(chan *runnerRef, maxQueue),
		unloadedCh:         make(chan any, maxQueue),
		cachePruneCh:       make(chan struct{}, 1),
		wakeSchedCh:        make(chan struct{}, 1),
		lifecycleCtx:       ctx,
		loaded:             make(map[string][]*runnerRef),
		hostKVCacheDir:     hostDir,
		ownsHostKVCacheDir: ownsDir,
		newServerFn:        llm.NewLlamaServer,
		getGpuFn:           discover.GPUDevices,
		getSystemInfoFn:    discover.GetSystemInfo,
		waitForRecovery:    5 * time.Second,
	}
	sched.loadFn = sched.load
	if ownsDir && hostDir != "" && ctx != nil {
		go func(dir string) {
			<-ctx.Done()
			_ = os.RemoveAll(dir)
		}(hostDir)
	}
	return sched
}

// schedulerModelKey returns the scheduler map key for a model.
// GGUF-backed models use ModelPath; safetensors/image models without a
// ModelPath use the selected manifest digest so distinct child manifests don't
// collide.
func schedulerModelKey(m *Model) string {
	if m == nil {
		return ""
	}
	if m.ModelPath != "" {
		if len(m.ModelShardPaths) > 0 {
			// NUL cannot appear in a file path, so it unambiguously separates shard paths.
			return strings.Join(m.modelPaths(), "\x00")
		}
		return m.ModelPath
	}
	if m.ManifestDigest != "" {
		return "manifest:" + m.ManifestDigest
	}
	if m.Digest != "" {
		return "digest:" + m.Digest
	}
	if m.Name != "" {
		return "name:" + m.Name
	}
	if m.ShortName != "" {
		return "short:" + m.ShortName
	}
	return ""
}

func resolveContextShift(shift *bool, m *Model) bool {
	if !canContextShift(m) {
		return false
	}
	if shift != nil {
		return *shift
	}

	return supportsContextShift(m)
}

// launchContextShift ignores shift:false so that clients with different
// shift settings share a runner; llm enforces shift:false per request.
func launchContextShift(shift *bool, m *Model) bool {
	return resolveContextShift(shift, m) || resolveContextShift(nil, m)
}

// canContextShift is false for models with a projector: llama-server disables
// context shift whenever one is loaded, even when explicitly requested.
func canContextShift(m *Model) bool {
	return m == nil || len(m.ProjectorPaths) == 0
}

func supportsContextShift(m *Model) bool {
	if m == nil {
		return true
	}

	if m.Config.ModelFamily == "deepseek2" || slices.Contains(m.Config.ModelFamilies, "deepseek2") {
		return false
	}

	return true
}

func effectiveModelContext(numCtx int, f *gguf.Model) int {
	return effectiveContext(numCtx, modelTrainContext(f))
}

func modelTrainContext(f *gguf.Model) int {
	if f == nil {
		return 0
	}

	return int(f.KV().ContextLength())
}

func effectiveContext(numCtx, trainCtx int) int {
	if trainCtx > 0 && numCtx > trainCtx {
		return trainCtx
	}

	return numCtx
}

func minimumRunnerContextLength(m *Model) int {
	if m.CheckCapabilities(model.CapabilityVision) == nil || len(m.ProjectorPaths) > 0 {
		// multimodal models require at least 2048 context
		return 2048
	}
	return 4
}

func (s *Scheduler) getRunner(c context.Context, m *Model, opts api.Options, sessionDuration *api.Duration, numCtxAuto bool, numBatchAuto bool, shift *bool) (chan *runnerRef, chan error) {
	return s.getRunnerWithCtxSource(c, m, opts, sessionDuration, numCtxAuto, false, numBatchAuto, shift)
}

func (s *Scheduler) getRunnerWithCtxSource(c context.Context, m *Model, opts api.Options, sessionDuration *api.Duration, numCtxAuto bool, numCtxFromEnv bool, numBatchAuto bool, shift *bool) (chan *runnerRef, chan error) {
	opts.NumCtx = max(opts.NumCtx, minimumRunnerContextLength(m))
	meta := schedulingMetaFromContext(c)
	origin := requestOriginMetaFromContext(c)
	seq := s.enqueueSeq.Add(1)
	reqID := ""
	clientIP := ""
	endpoint := ""
	if origin != nil {
		reqID = origin.reqID
		clientIP = origin.clientIP
		endpoint = origin.endpoint
	}
	if reqID == "" {
		reqID = fmt.Sprintf("r-%06x", s.reqIDSeq.Add(1))
	}
	if clientIP == "" && meta.clientID != "" {
		rawClient := meta.clientID
		if idx := strings.Index(rawClient, "|idem:"); idx >= 0 {
			rawClient = rawClient[:idx]
		}
		clientIP = rawClient
	}

	req := &LlmRequest{
		ctx:             c,
		model:           m,
		opts:            opts,
		sessionDuration: sessionDuration,
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		numCtxAuto:      numCtxAuto,
		numCtxFromEnv:   numCtxFromEnv,
		numBatchAuto:    numBatchAuto,
		shift:           shift,
		reqID:           reqID,
		clientIP:        clientIP,
		endpoint:        endpoint,
		originMeta:      origin,
		priority:        meta.priority,
		prefixHashes:    meta.prefixHashes,
		estimatedTokens: meta.estimatedTokens,
		clientID:        meta.clientID,
		requestDigest:   meta.requestDigest,
		isExplicitRetry: meta.isExplicitRetry,
		enqueueSeq:      seq,
		enqueuedAt:      time.Now(),
	}

	if s.tryAcquireIdleReplica(c, req) {
		return req.successCh, req.errCh
	}

	select {
	case s.pendingReqCh <- req:
	default:
		req.errCh <- ErrMaxQueue
	}
	return req.successCh, req.errCh
}

// Returns immediately, spawns go routines for the scheduler which will shutdown when ctx is done
func (s *Scheduler) Run(ctx context.Context) {
	slog.Debug("starting llm scheduler")
	if ctx != nil {
		s.lifecycleCtx = ctx
	}
	s.completedLoopActive.Store(true)
	go mlxrunner.RunCacheCleanup(ctx, s.cachePruneCh)
	go func() {
		s.processPending(ctx)
	}()

	go func() {
		s.processCompleted(ctx)
	}()

	go func() {
		s.monitorActiveVRAMPressure(ctx)
	}()
}

// Cleanup never delays a request or queues more than one follow-up scan.
func (s *Scheduler) pruneCache() {
	select {
	case s.cachePruneCh <- struct{}{}:
	default:
	}
}

func (s *Scheduler) processPending(ctx context.Context) {
	maxRunners := envconfig.MaxRunners()

	for {
		if ctx.Err() != nil {
			slog.Debug("shutting down scheduler pending loop")
			return
		}
		s.drainPendingToWaitQueue()

		if s.dispatchHighestPriorityRunnable(ctx, &maxRunners) {
			continue
		}

		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler pending loop")
			return
		case req := <-s.pendingReqCh:
			s.enqueueWaiter(req)
		case <-s.wakeSchedCh:
		case <-s.unloadedCh:
			slog.Debug("received unload event while waiting for runnable requests")
		}
	}
}

func (s *Scheduler) dispatchHighestPriorityRunnable(ctx context.Context, maxRunners *uint) bool {
	candidates := s.orderedWaitQueueSnapshot()
	blockedModels := make(map[string]bool)
	for _, pending := range candidates {
		if pending.ctx.Err() != nil {
			if s.removeWaiter(pending) {
				select {
				case pending.errCh <- pending.ctx.Err():
				default:
				}
			}
			continue
		}

		pendingKey := schedulerModelKey(pending.model)
		if blockedModels[pendingKey] {
			// Strict priority per model: never let a lower-priority request for the same model
			// leapfrog an already-checked higher-priority request during the same scan pass.
			continue
		}
		s.loadedMu.Lock()
		replicas := slices.Clone(s.loaded[pendingKey])
		allRunners := s.allLoadedRunnersLocked()
		loadedCount := len(allRunners)
		occupiedGPUs := s.occupiedGPUsForModelLocked(pendingKey)
		runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(allRunners))
		for _, r := range allRunners {
			runnersSnapshot = append(runnersSnapshot, r)
		}
		s.loadedMu.Unlock()

		var compatibleReplicas []*runnerRef
		for _, r := range replicas {
			if r.reloadReason(ctx, pending) == "" {
				compatibleReplicas = append(compatibleReplicas, r)
			}
		}

		// Step 1 & 2: Idle compatible replica holding longest matching prefix, else any idle replica.
		if idleBest := selectBestReplica(compatibleReplicas, pending, true); idleBest != nil {
			if !s.removeWaiter(pending) {
				continue
			}
			if err := s.wakeParkedRunnerIfNeeded(ctx, idleBest); err != nil {
				s.enqueueWaiter(pending)
				blockedModels[pendingKey] = true
				continue
			}
			if pending.tryUseIdleRunner(idleBest, s.finishedReqCh) {
				pending.schedAttempts++
				logutil.Trace("dispatched queued request to idle replica", "model", pendingKey, "replica", idleBest.replicaID)
				return true
			}
			// Replica became busy concurrently; re-park preserving enqueueSeq.
			s.enqueueWaiter(pending)
			continue
		}

		// If compatible replicas exist (all busy), check Step 3 (scale-out) and Step 4 (parallel batch) before popping;
		// if neither is possible (Step 5: all replicas' KV/slots full), leave request parked in priority queue!
		if len(compatibleReplicas) > 0 {
			canScale := false
			knownGPUs := int(s.lastKnownGPUCount.Load())
			if knownGPUs <= 0 || len(compatibleReplicas) < s.effectiveMaxReplicas(knownGPUs) {
				s.refreshAllVRAMTelemetry(ctx)
				var rawGPUs []ml.DeviceInfo
				if pending.opts.NumGPU != 0 {
					rawGPUs = s.getGpuFn(ctx, runnersSnapshot)
					if len(rawGPUs) > 0 {
						s.lastKnownGPUCount.Store(int32(len(rawGPUs)))
					}
				}
				gpus := slices.Clone(rawGPUs)
				systemInfo := s.getSystemInfoFn()
				if *maxRunners <= 0 {
					probeGPUs := rawGPUs
					if pending.opts.NumGPU == 0 {
						probeGPUs = s.getGpuFn(ctx, runnersSnapshot)
					}
					if !hasVMMCapableDiscreteGPU(probeGPUs) {
						*maxRunners = uint(defaultModelsPerGPU * max(len(probeGPUs), 1))
					}
				}
				s.updateFreeSpace(gpus)

				if len(compatibleReplicas) < s.effectiveMaxReplicas(len(gpus)) {
					fitNow, fitAfterEvict := s.canSpawnSingleGPUReplica(pending, systemInfo, gpus, rawGPUs, occupiedGPUs)
					if fitNow && (*maxRunners == 0 || loadedCount < int(*maxRunners)) {
						canScale = true
					} else if (fitNow || fitAfterEvict) && s.findIdleRunnerExcludingModel(pendingKey) != nil {
						canScale = true
					}
				}
			}

			if !canScale {
				for _, r := range compatibleReplicas {
					r.refreshKVTelemetry(ctx)
				}
				batchBest := selectBestReplica(compatibleReplicas, pending, false)
				if batchBest == nil {
					if !s.completedLoopActive.Load() {
						batchBest = compatibleReplicas[0]
					} else {
						// Step 5: All compatible replicas' slots / KV pools are full -> keep parked in priority queue!
						blockedModels[pendingKey] = true
						continue
					}
				}
				if !s.removeWaiter(pending) {
					continue
				}
				pending.schedAttempts++
				logutil.Trace("batching queued request onto busy replica", "model", pendingKey, "replica", batchBest.replicaID)
				pending.useLoadedRunner(batchBest, s.finishedReqCh)
				return true
			}
		}

		// Pop and run full load / reload / scale-out state machine for this request
		if !s.removeWaiter(pending) {
			continue
		}
		if !s.executePendingLoadOrDispatch(ctx, pending, maxRunners) {
			return false
		}
		return true
	}
	return false
}

func (s *Scheduler) executePendingLoadOrDispatch(ctx context.Context, pending *LlmRequest, maxRunners *uint) bool {
	pending.schedAttempts++
	if pending.ctx.Err() != nil {
		slog.Debug("pending request cancelled or timed out, skipping scheduling")
		select {
		case pending.errCh <- pending.ctx.Err():
		default:
		}
		return true
	}
	logutil.Trace("processing incoming request", "model", pending.model.ModelPath)

	for {
		var runnerToExpire *runnerRef
		pendingKey := schedulerModelKey(pending.model)
		pending.spawningReplica = false

		s.loadedMu.Lock()
		replicas := slices.Clone(s.loaded[pendingKey])
		allRunners := s.allLoadedRunnersLocked()
		loadedCount := len(allRunners)
		occupiedGPUs := s.occupiedGPUsForModelLocked(pendingKey)
		runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(allRunners))
		for _, r := range allRunners {
			runnersSnapshot = append(runnersSnapshot, r)
		}
		s.loadedMu.Unlock()

		var compatibleReplicas []*runnerRef
		var incompatibleIdle *runnerRef
		var incompatibleAny *runnerRef
		for _, r := range replicas {
			if reason := r.reloadReason(ctx, pending); reason != "" {
				slog.Info("replica incompatible with incoming request", "reason", reason, "runner", r)
				if incompatibleAny == nil {
					incompatibleAny = r
				}
				r.refMu.Lock()
				if r.isIdleLocked() && incompatibleIdle == nil {
					incompatibleIdle = r
				}
				r.refMu.Unlock()
			} else {
				compatibleReplicas = append(compatibleReplicas, r)
			}
		}

		if idleBest := selectBestReplica(compatibleReplicas, pending, true); idleBest != nil {
			if err := s.wakeParkedRunnerIfNeeded(ctx, idleBest); err != nil {
				s.enqueueWaiter(pending)
				return true
			}
			if pending.tryUseIdleRunner(idleBest, s.finishedReqCh) {
				logutil.Trace("dispatched to idle replica", "model", pendingKey, "replica", idleBest.replicaID)
				return true
			}
		}

		if len(compatibleReplicas) == 0 && len(replicas) > 0 {
			if incompatibleIdle != nil {
				runnerToExpire = incompatibleIdle
			} else {
				runnerToExpire = incompatibleAny
			}
		} else {
			// Fast-path: when compatible replicas already reach the effective replica ceiling for known GPUs,
			// batch directly onto an available slot without redundant GPU/VMM telemetry polls.
			knownGPUs := int(s.lastKnownGPUCount.Load())
			if knownGPUs > 0 && len(compatibleReplicas) > 0 && len(compatibleReplicas) >= s.effectiveMaxReplicas(knownGPUs) {
				if batchBest := selectBestReplica(compatibleReplicas, pending, false); batchBest != nil {
					logutil.Trace("fast-path batching onto busy replica", "model", pendingKey, "replica", batchBest.replicaID)
					pending.useLoadedRunner(batchBest, s.finishedReqCh)
					return true
				}
				s.enqueueWaiter(pending)
				return true
			}

			s.refreshAllVRAMTelemetry(ctx)
			var rawGPUs []ml.DeviceInfo
			if pending.opts.NumGPU != 0 {
				rawGPUs = s.getGpuFn(ctx, runnersSnapshot)
				if len(rawGPUs) > 0 {
					s.lastKnownGPUCount.Store(int32(len(rawGPUs)))
				}
			}
			gpus := slices.Clone(rawGPUs)
			systemInfo := s.getSystemInfoFn()
			if *maxRunners <= 0 {
				probeGPUs := rawGPUs
				if pending.opts.NumGPU == 0 {
					probeGPUs = s.getGpuFn(ctx, runnersSnapshot)
				}
				if !hasVMMCapableDiscreteGPU(probeGPUs) {
					*maxRunners = uint(defaultModelsPerGPU * max(len(probeGPUs), 1))
					slog.Debug("updating default concurrency", "OLLAMA_MAX_LOADED_MODELS", *maxRunners, "gpu_count", len(gpus))
				}
			}
			s.updateFreeSpace(gpus)

			wantSpawnReplica := false
			evictOtherModelForReplica := false
			if len(compatibleReplicas) > 0 {
				maxReplicas := s.effectiveMaxReplicas(len(gpus))
				if len(compatibleReplicas) < maxReplicas {
					fitNow, fitAfterEvict := s.canSpawnSingleGPUReplica(pending, systemInfo, gpus, rawGPUs, occupiedGPUs)
					if fitNow && (*maxRunners == 0 || loadedCount < int(*maxRunners)) {
						wantSpawnReplica = true
						pending.spawningReplica = true
						gpus = filterUnusedGPUsForReplica(gpus, occupiedGPUs)
					} else if (fitNow || fitAfterEvict) && s.findIdleRunnerExcludingModel(pendingKey) != nil {
						evictOtherModelForReplica = true
					}
				}
			}

			if len(compatibleReplicas) > 0 && !wantSpawnReplica && !evictOtherModelForReplica {
				if batchBest := selectBestReplica(compatibleReplicas, pending, false); batchBest != nil {
					logutil.Trace("batching onto busy replica", "model", pendingKey, "replica", batchBest.replicaID)
					pending.useLoadedRunner(batchBest, s.finishedReqCh)
					return true
				}
				// Re-park in priority queue if capacity disappeared mid-flight
				s.enqueueWaiter(pending)
				return true
			}

			if evictOtherModelForReplica {
				runnerToExpire = s.findIdleRunnerExcludingModel(pendingKey)
			} else if *maxRunners > 0 && loadedCount >= int(*maxRunners) {
				slog.Debug("max runners achieved, unloading one to make room", "runner_count", loadedCount)
				runnerToExpire = s.findRunnerToUnload()
			} else if loadedCount == 0 {
				slog.Debug("loading first model", "model", pending.model.ModelPath)
				if s.loadFn(pending, systemInfo, gpus, false) {
					slog.Debug("first model load requested retry", "model", pending.model.ModelPath)
					continue
				}
				return true
			} else {
				logutil.Trace("loading additional model/replica", "model", pending.model.ModelPath)
				needEvict := s.loadFn(pending, systemInfo, gpus, true)
				if !needEvict {
					slog.Debug("new model/replica fits with existing models, loading")
					return true
				}
				// Tier 1 -> Tier 2 -> Tier 3 reclamation across loaded VMM runners before Tier 4 process eviction!
				if !pending.vmmReclaimAttempted {
					pending.vmmReclaimAttempted = true
					freeSum, _, _ := usableGPUVRAM(systemInfo, gpus)
					estNeed := uint64(modelFileSize(pending.model.ModelPath)) + uint64(512*format.MebiByte)
					wantBytes := max(uint64(512*format.MebiByte), pending.vmmRequiredDeficit)
					if estNeed > freeSum {
						wantBytes = max(wantBytes, estNeed-freeSum)
					}
					if freed := s.reclaimVRAMForLoad(ctx, pendingKey, wantBytes); freed > 0 {
						slog.Info("reclaimed VRAM via VMM page table without unloading runners",
							"for_model", pendingKey, "freed", format.HumanBytes2(freed))
						continue
					}
				}
				if pending.oomRetryAttempted {
					if !s.evictAllAndWait(ctx, pendingKey) {
						return false
					}
					continue
				}
				runnerToExpire = s.findRunnerToUnload()
			}
		}

		if runnerToExpire == nil {
			slog.Debug("runner to expire was nil, retrying")
			continue
		}
		runnerToExpire.refMu.Lock()
		slog.Debug("resetting model to expire immediately to make room", "runner", runnerToExpire, "refCount", runnerToExpire.refCount)
		if runnerToExpire.expireTimer != nil {
			runnerToExpire.expireTimer.Stop()
			runnerToExpire.expireTimer = nil
		}
		runnerToExpire.sessionDuration = 0
		if runnerToExpire.refCount <= 0 && runnerToExpire.inFlightPending == 0 {
			s.expiredCh <- runnerToExpire
		}
		runnerToExpire.refMu.Unlock()
		slog.Debug("waiting for pending requests to complete and unload to occur", "runner", runnerToExpire)
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler pending loop")
			return false
		case <-s.unloadedCh:
			slog.Debug("unload completed", "runner", runnerToExpire)
			continue
		}
	}
}

func (s *Scheduler) processCompleted(ctx context.Context) {
	s.completedLoopActive.Store(true)
	// Process completed requests, expired timers, and unloading models
	for {
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler completed loop")
			return
		case finished := <-s.finishedReqCh:
			finishedKey := schedulerModelKey(finished.model)
			runner := finished.assignedRunner
			if runner == nil {
				s.loadedMu.Lock()
				if list := s.loaded[finishedKey]; len(list) > 0 {
					runner = list[0]
				}
				s.loadedMu.Unlock()
			}
			if runner == nil {
				slog.Error("finished request signal received after model unloaded", "modelPath", finishedKey)
				continue
			}
			runner.refMu.Lock()
			runner.releaseKVForRequestLocked(finished)
			if runner.refCount > 0 {
				runner.refCount--
			}
			runner.refMu.Unlock()
			runner.refreshKVTelemetry(ctx)
			runner.refMu.Lock()
			if runner.refCount <= 0 && runner.inFlightPending == 0 {
				s.armIdleRunnerExpirationLocked(runner, 0)
			}
			slog.Debug("after processing request finished event", "runner", runner, "refCount", runner.refCount)
			runner.refMu.Unlock()
			s.notifySchedulerWake()
		case runner := <-s.expiredCh:
			slog.Debug("runner expired event received", "runner", runner)
			runner.refMu.Lock()
			if runner.refCount > 0 || runner.inFlightPending > 0 {
				slog.Debug("expired event with positive ref count, retrying", "runner", runner, "refCount", runner.refCount)
				go func(runner *runnerRef) {
					// We can't unload yet, but want to as soon as the current request completes
					// So queue up another expired event
					time.Sleep(10 * time.Millisecond)
					s.expiredCh <- runner
				}(runner)
				runner.refMu.Unlock()
				continue
			}

			s.loadedMu.Lock()
			slog.Debug("got lock to unload expired event", "runner", runner)
			runnerToUnload := s.findLoadedRunnerLocked(runner)
			if runnerToUnload == nil {
				if runner.unloaded {
					s.loadedMu.Unlock()
					runner.refMu.Unlock()
					slog.Debug("duplicate expired event, ignoring", "runner", runner)
				} else {
					slog.Debug("orphaned runner shutting down", "orphan", runner)
					s.loadedMu.Unlock()
					runner.unload()
					runner.refMu.Unlock()
				}
			} else {
				slog.Debug("starting background wait for VRAM recovery", "runner", runner)
				allRunners := s.allLoadedRunnersLocked()
				runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(allRunners))
				for _, r := range allRunners {
					runnersSnapshot = append(runnersSnapshot, r)
				}
				s.loadedMu.Unlock()
				finished := s.waitForVRAMRecovery(runner, runnersSnapshot)
				// Keep the runner accounted for until Close finishes, without
				// blocking requests for other loaded models during shutdown.
				runner.unload()
				s.loadedMu.Lock()
				s.removeLoadedRunnerLocked(runner)
				s.loadedMu.Unlock()
				slog.Debug("runner terminated and removed from list, blocking for VRAM recovery", "runner", runner)
				<-finished
				runner.refMu.Unlock()
				slog.Debug("sending an unloaded event", "runner", runner)
				s.pruneCache()
				s.unloadedCh <- struct{}{}
				s.notifySchedulerWake()
			}
		}
	}
}

func (pending *LlmRequest) tryUseIdleRunner(runner *runnerRef, finished chan *LlmRequest) bool {
	runner.refMu.Lock()
	if !runner.isIdleLocked() || runner.unloaded || runner.model.Load() == nil {
		runner.refMu.Unlock()
		return false
	}
	runner.refCount++
	runner.reserveKVForRequestLocked(pending)
	runner.recordPrefixHashesLocked(pending.prefixHashes)
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	if pending.sessionDuration != nil {
		runner.sessionDuration = pending.sessionDuration.Duration
	}
	pending.assignedRunner = runner
	repID := runner.replicaID
	gpuLabels := formatDeviceIDLabels(runner.gpus)
	inFlight := int(runner.activeLoadLocked())
	slots := runner.numParallel
	s := runner.sched
	runner.refMu.Unlock()

	if s != nil {
		s.recordJobStarted(pending, repID, gpuLabels, inFlight, slots)
	}
	pending.successCh <- runner
	go func() {
		<-pending.ctx.Done()
		if s != nil {
			s.recordJobFinished(pending)
		}
		slog.Debug("context for request finished", "runner", runner)
		finished <- pending
	}()
	return true
}

// Complete the pending request and send the runner back to the requester
// Wires up a finished event after the request context is completed
// Updates session duration, and resets expiration timer
func (pending *LlmRequest) useLoadedRunner(runner *runnerRef, finished chan *LlmRequest) {
	s := runner.sched
	runner.refMu.Lock()
	defer runner.refMu.Unlock()
	runner.refCount++
	runner.reserveKVForRequestLocked(pending)
	runner.recordPrefixHashesLocked(pending.prefixHashes)
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	if pending.sessionDuration != nil {
		runner.sessionDuration = pending.sessionDuration.Duration
	}
	pending.assignedRunner = runner
	repID := runner.replicaID
	gpuLabels := formatDeviceIDLabels(runner.gpus)
	inFlight := int(runner.activeLoadLocked())
	slots := runner.numParallel
	if s != nil {
		s.recordJobStarted(pending, repID, gpuLabels, inFlight, slots)
	}
	pending.successCh <- runner
	go func() {
		<-pending.ctx.Done()
		if s != nil {
			s.recordJobFinished(pending)
		}
		slog.Debug("context for request finished", "runner", runner)
		finished <- pending
	}()
}

// load creates a new model based on req and loads it. If requireFull is true then the model must be loaded fully onto GPUs
// (if any). Returns whether the scheduler needs to evict a model to make this one fit.
func (s *Scheduler) load(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool {
	rawParallel := int(s.numParallelSetting())
	kvParallelScale := max(rawParallel, 1)
	numParallel := kvParallelScale
	autoParallel := false
	completion := req.model.CheckCapabilities(model.CapabilityCompletion) == nil

	// MLX owns batching for generation, scoring, embeddings and speech.
	// Keep the existing serial load for llama.cpp non-completion models.
	// For completion models with OLLAMA_NUM_PARALLEL unset/0 (auto), provision a
	// dynamic multi-slot pool sharing the unified block-paged KV pool without
	// multiplying KV VRAM allocation by the slot descriptor count.
	if !completion && !req.model.IsMLX() {
		numParallel = 1
		kvParallelScale = 1
	} else if completion && !req.model.IsMLX() && rawParallel <= 0 {
		if hasVMMCapableDiscreteGPU(gpus) && llm.LlamaServerFlashAttention(gpus) != ml.FlashAttentionDisabled {
			numParallel = MaxVMMAutoParallelSlots
		} else {
			numParallel = DefaultPagedAutoParallelSlots
		}
		autoParallel = true
	}

	sessionDuration := envconfig.KeepAlive()
	if req.sessionDuration != nil {
		sessionDuration = req.sessionDuration.Duration
	}

	s.loadedMu.Lock()
	llama := s.activeLoading
	var f *gguf.Model
	loadGpus := gpus
	var launchOpts api.Options
	var resolvedSplitMode string
	var finalPredictedCtx int

	if llama == nil {
		var err error
		if !req.model.IsMLX() {
			var loadErr error
			f, loadErr = llm.LoadModel(req.model.ModelPath, 1024, req.model.ModelShardPaths...)
			if loadErr != nil {
				slog.Info("failed to load model metadata", "model", req.model.ModelPath, "error", loadErr)
				req.errCh <- loadErr
				s.loadedMu.Unlock()
				return false
			}

			gpuOnly := s.gpuOnlyEnabled()
			initFA := llm.LlamaServerFlashAttention(gpus)
			vmmDynamic := completion && hasVMMCapableDiscreteGPU(gpus) && initFA != ml.FlashAttentionDisabled
			if vmmDynamic && req.numCtxAuto && f != nil {
				if trainCtx := int(f.KV().ContextLength()); trainCtx > req.opts.NumCtx {
					req.opts.NumCtx = trainCtx
				}
			}
			canShrinkRecurrentSlots := autoParallel || (gpuOnly && llm.ComputeRecurrentBytesPerSlot(f) > 0)
			canShrinkCtx := req.numCtxAuto || (gpuOnly && req.numCtxFromEnv)
			placementSlots := numParallel
			if canShrinkRecurrentSlots {
				placementSlots = 1
			}
			predictedCtx := s.resolvePagedKVPoolTokensDynamic(req.opts.NumCtx, f, gpus, kvParallelScale, completion, vmmDynamic && req.numCtxAuto)
			predicted := predictModelVRAMWithFA(req.model, f, predictedCtx, placementSlots, initFA)
			if gpuOnly {
				allFree, allTotal, allCount := usableGPUVRAM(systemInfo, gpus)
				if req.opts.NumGPU == 0 {
					req.errCh <- newGPUOnlyVRAMError(http.StatusInsufficientStorage, "CPU-only execution (num_gpu=0) is disabled", predicted, allFree, allTotal)
					s.loadedMu.Unlock()
					return false
				}
				if explicitPartialGPUOffload(req.opts, f) {
					req.errCh <- newGPUOnlyVRAMError(http.StatusInsufficientStorage, fmt.Sprintf("partial GPU offload (num_gpu=%d < %d layers) is disabled", req.opts.NumGPU, f.KV().BlockCount()+1), predicted, allFree, allTotal)
					s.loadedMu.Unlock()
					return false
				}
				if allCount == 0 {
					req.errCh <- newGPUOnlyVRAMError(http.StatusInsufficientStorage, "no GPU devices available", predicted, 0, 0)
					s.loadedMu.Unlock()
					return false
				}
			}

			modelWeightsOnly := predictModelVRAMWithFA(req.model, f, 0, 1, initFA)
			placementTarget := predicted
			if vmmDynamic && req.numCtxAuto {
				placementTarget = predictVMMBootVRAMWithFA(req.model, f, min(predictedCtx, 4096), initFA)
			}
			loadGpus, launchOpts = s.selectDynamicModelPlacement(systemInfo, gpus, f, modelWeightsOnly, placementTarget, req.opts, completion)
			flashAttention := llm.LlamaServerFlashAttention(loadGpus)
			placementVMM := completion && hasVMMCapableDiscreteGPU(gpusForPlacement(loadGpus, launchOpts)) && flashAttention != ml.FlashAttentionDisabled
			if updatedCtx := s.resolvePagedKVPoolTokensDynamic(req.opts.NumCtx, f, gpusForPlacement(loadGpus, launchOpts), kvParallelScale, completion, placementVMM && req.numCtxAuto); updatedCtx != predictedCtx {
				predictedCtx = updatedCtx
			}
			predicted = predictModelVRAMWithFA(req.model, f, predictedCtx, numParallel, flashAttention)
			availableForBatch, _, _ := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
			req.applyAutomaticGenerationBatch(completion, predictedCtx, predictModelVRAMWithFA(req.model, f, predictedCtx, placementSlots, flashAttention), availableForBatch, flashAttention, loadGpus)
			launchOpts.NumBatch = req.opts.NumBatch
			var batchMemory uint64
			launchOpts.NumBatch, batchMemory = llm.LlamaServerBatch(f, launchOpts, completion)
			predictedForLoad := predicted + batchMemory

			pf := preFlightFitState{
				sched:                   s,
				req:                     req,
				f:                       f,
				loadGpus:                loadGpus,
				launchOpts:              &launchOpts,
				availableForBatch:       availableForBatch,
				flashAttention:          flashAttention,
				completion:              completion,
				vmmDynamic:              placementVMM,
				autoParallel:            autoParallel,
				canShrinkRecurrentSlots: canShrinkRecurrentSlots,
				canShrinkCtx:            canShrinkCtx,
				placementSlots:          placementSlots,
				kvParallelScale:         kvParallelScale,
				numParallel:             numParallel,
				predictedCtx:            predictedCtx,
				batchMemory:             batchMemory,
				predicted:               predicted,
				predictedForLoad:        predictedForLoad,
			}
			syncFromPF := func() {
				numParallel = pf.numParallel
				predictedCtx = pf.predictedCtx
				batchMemory = pf.batchMemory
				predicted = pf.predicted
				predictedForLoad = pf.predictedForLoad
			}
			pf.recompute()
			syncFromPF()

			if gpuOnly {
				placementGpus := gpusForPlacement(loadGpus, launchOpts)
				placeFree, placeTotal, placeCount := usableGPUVRAM(systemInfo, placementGpus)
				minSingleCardCtx := predictedCtx
				if canShrinkCtx {
					minSingleCardCtx = min(minSingleCardCtx, 4096)
				}
				minLoadPrediction := predictModelVRAMWithFA(req.model, f, minSingleCardCtx, placementSlots, flashAttention) + batchMemory
				if placementVMM {
					minLoadPrediction = predictVMMBootVRAMWithFA(req.model, f, min(minSingleCardCtx, 2048), flashAttention) + batchMemory
				}
				if len(placementGpus) == 1 && len(gpus) > 1 && req.opts.MainGPU == nil && minLoadPrediction > placeTotal {
					groups := ml.ByLibrary(gpus)
					if len(groups) > 0 {
						loadGpus = bestGPUGroupByAvailableMemory(systemInfo, groups)
						launchOpts = req.opts
						launchOpts.NumBatch = req.opts.NumBatch
						placementGpus = gpusForPlacement(loadGpus, launchOpts)
						placeFree, placeTotal, placeCount = usableGPUVRAM(systemInfo, placementGpus)
						availableForBatch, _, _ = availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
						flashAttention = llm.LlamaServerFlashAttention(loadGpus)
						placementVMM = completion && hasVMMCapableDiscreteGPU(placementGpus) && flashAttention != ml.FlashAttentionDisabled
						predictedCtx = s.resolvePagedKVPoolTokensDynamic(req.opts.NumCtx, f, placementGpus, kvParallelScale, completion, placementVMM && req.numCtxAuto)
						pf.loadGpus = loadGpus
						pf.availableForBatch = availableForBatch
						pf.flashAttention = flashAttention
						pf.vmmDynamic = placementVMM
						pf.predictedCtx = predictedCtx
						pf.recompute()
						syncFromPF()
					}
				}
				if placeCount == 0 {
					req.errCh <- newGPUOnlyVRAMError(http.StatusInsufficientStorage, "no usable GPU devices in placement", predictedForLoad, 0, 0)
					s.loadedMu.Unlock()
					return false
				}
				pf.fitToCap(placementGpus, placeTotal)
				syncFromPF()
				if predictedForLoad > placeTotal {
					req.errCh <- newGPUOnlyVRAMError(http.StatusInsufficientStorage, "model and minimum KV/compute buffers exceed total GPU VRAM capacity", predictedForLoad, placeFree, placeTotal)
					s.loadedMu.Unlock()
					return false
				}
				vmmCoResident := placementVMM && len(s.loaded) > 0 && s.hasVMMManagedLoadedRunnerLocked()
				canVMMReclaim := len(s.loaded) > 0 && !req.vmmReclaimAttempted && s.hasReclaimableVRAMLocked()
				hasIdleDonor := len(s.loaded) > 0 && s.hasIdleLoadedRunnerLocked()
				bootRequired := predictedForLoad
				if vmmCoResident {
					bootRequired = predictVMMBootVRAMWithFA(req.model, f, min(predictedCtx, 2048), flashAttention) + batchMemory
				}
				if bootRequired > placeFree {
					if requireFull && (canVMMReclaim || hasIdleDonor) {
						freeReserve := autoFitRuntimeReserve(req.model, f, batchMemory)
						req.vmmRequiredDeficit = (bootRequired + freeReserve - placeFree) + uint64(64*format.MebiByte)
						slog.Info("OLLAMA_GPU_ONLY: insufficient free VRAM, reclaiming/evicting before loading",
							"required", format.HumanBytes2(bootRequired+freeReserve),
							"available", format.HumanBytes2(placeFree))
						s.loadedMu.Unlock()
						return true
					}
					pf.fitToCap(placementGpus, placeFree)
					syncFromPF()
					if predictedForLoad > placeFree {
						req.errCh <- newGPUOnlyVRAMError(http.StatusServiceUnavailable, "insufficient currently available GPU VRAM without CPU offloading", predictedForLoad, placeFree, placeTotal)
						s.loadedMu.Unlock()
						return false
					}
				} else if placeFree > 0 {
					freeReserve := autoFitRuntimeReserve(req.model, f, batchMemory)
					if (placeFree <= freeReserve || bootRequired > placeFree-freeReserve) && requireFull && (canVMMReclaim || hasIdleDonor) {
						req.vmmRequiredDeficit = ((bootRequired + freeReserve) - placeFree) + uint64(64*format.MebiByte)
						slog.Info("OLLAMA_GPU_ONLY: insufficient free VRAM for runtime scratch reserve, reclaiming/evicting before loading",
							"required", format.HumanBytes2(bootRequired+freeReserve),
							"available", format.HumanBytes2(placeFree))
						s.loadedMu.Unlock()
						return true
					}
					if !vmmCoResident {
						pf.fitToCap(placementGpus, placeFree)
						syncFromPF()
					}
				}
			} else if autoParallel {
				placementGpus := gpusForPlacement(loadGpus, launchOpts)
				if placeFree, _, placeCount := usableGPUVRAM(systemInfo, placementGpus); placeCount > 0 && placeFree > 0 {
					if capped := capAutoParallelSlotsForVRAMWithFA(req.model, f, predictedCtx, batchMemory, numParallel, placeFree, flashAttention); capped != numParallel {
						pf.numParallel = capped
						pf.recompute()
						syncFromPF()
					}
				}
			}
			finalPredictedCtx = predictedCtx

			// Pre-flight check for non-gpuOnly heuristic mode (gpuOnly already validated exact
			// byte-level placeTotal, placeFree, and autoFitRuntimeReserve above).
			if !gpuOnly && requireFull && !explicitPartialGPUOffload(launchOpts, f) && len(s.loaded) > 0 && len(loadGpus) > 0 {
				freeMemory, gpuFreeMemory, systemLimited := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
				// Use 80% of free memory as threshold to leave headroom.
				if predictedForLoad > freeMemory*80/100 {
					slog.Info("llama-server model predicted to exceed available memory, evicting",
						"predicted", format.HumanBytes2(predictedForLoad),
						"predicted_num_ctx", predictedCtx,
						"num_batch", launchOpts.NumBatch,
						"available", format.HumanBytes2(freeMemory),
						"gpu_free", format.HumanBytes2(gpuFreeMemory),
						"system_free", format.HumanBytes2(systemInfo.FreeMemory),
						"system_limited", systemLimited)
					s.loadedMu.Unlock()
					return true
				}
				slog.Info("llama-server model fits alongside existing models",
					"predicted", format.HumanBytes2(predictedForLoad),
					"predicted_num_ctx", predictedCtx,
					"num_batch", launchOpts.NumBatch,
					"available", format.HumanBytes2(freeMemory),
					"gpu_free", format.HumanBytes2(gpuFreeMemory),
					"system_free", format.HumanBytes2(systemInfo.FreeMemory),
					"system_limited", systemLimited)
			}

			launchOpts = s.applyLlamaServerMmapDefaults(req, launchOpts, systemInfo, loadGpus, f, kvParallelScale)

			placementGpus := gpusForPlacement(loadGpus, launchOpts)
			availPlacementVRAM, _, _ := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
			fullGPUOffload := gpuOnly || (launchOpts.NumGPU != 0 && !explicitPartialGPUOffload(launchOpts, f) && (availPlacementVRAM == 0 || predicted <= availPlacementVRAM))
			splitWeights := s.effectiveSplitWeightsForGPUs(placementGpus)
			resolvedSplitMode = llm.ResolveMultiGPUSplitModeWithWeights(
				s.SplitMode(),
				f.KV().Architecture(),
				f.KV().Bool("prism.hadamard"),
				f,
				placementGpus,
				splitWeights,
				!completion,
				fullGPUOffload,
			)

			config := llamaServerConfigForModel(req.model)
			config.ContextShift = launchContextShift(req.shift, req.model)
			config.GPUOnly = gpuOnly
			if len(splitWeights) == len(placementGpus) && len(splitWeights) > 1 {
				config.TensorSplit = llm.FormatTensorSplitWeights(splitWeights)
			}
			if gpuOnly {
				if canShrinkCtx {
					config.FitMinCtx = 4096
				} else if completion {
					config.FitMinCtx = llm.AlignPagedKVTokens(effectiveModelContext(req.opts.NumCtx, f))
				}
				if canShrinkRecurrentSlots {
					config.FitMinSlots = 1
				} else {
					config.FitMinSlots = max(numParallel, 1)
				}
			}
			if resolvedSplitMode == "tp" || resolvedSplitMode == "layer" {
				config.SplitMode = resolvedSplitMode
			} else {
				config.SplitMode = s.SplitMode()
			}
			config.KVVRAMBudget = s.KVVRAMBudget()
			config.KVPoolTokens = predictedCtx
			config.DisplayName = modelDisplayLabel(req.model)
			config.ReplicaID = s.nextReplicaSeq + 1
			hostBytes, hostSet := s.HostKVCacheBytes()
			config.HostKVCacheBytes = hostBytes
			config.HostKVCacheSet = hostSet
			config.HostKVCacheDir = s.HostKVCacheDir()
			if config.ManifestDigest == "" && req.model.ManifestDigest != "" {
				config.ManifestDigest = req.model.ManifestDigest
			}
			effKVType := llm.EffectiveKVCacheType(f, flashAttention)
			bootEst := predictedForLoad
			if placementVMM {
				bootEst = predictVMMBootVRAMWithFA(req.model, f, min(predictedCtx, 2048), flashAttention) + batchMemory
			}
			logScheduleLoadPlan(
				req.model,
				placementGpus,
				resolvedSplitMode,
				config.TensorSplit,
				effKVType,
				predictedCtx,
				numParallel,
				launchOpts.NumBatch,
				placementVMM,
				envconfig.LazyMMProj() && len(req.model.ProjectorPaths) > 0,
				bootEst,
			)
			llama, err = s.newServerFn(systemInfo, loadGpus, req.model.ModelPath, f, req.model.AdapterPaths, req.model.ProjectorPaths, launchOpts, numParallel, config)
			if err != nil {
				// some older models are not compatible with newer versions of llama.cpp
				// show a generalized compatibility error until there is a better way to
				// check for model compatibility
				if errors.Is(err, gguf.ErrUnsupported) || strings.Contains(err.Error(), "failed to load model") {
					err = fmt.Errorf("%v: this model may be incompatible with your version of Ollama. If you previously pulled this model, try updating it by running `ollama pull %s`", err, req.model.ShortName)
				}
			}
		} else {
			llama, err = mlxrunner.NewClient(req.model.ShortName, req.opts.NumCtx, req.numCtxAuto)
		}
		if err != nil {
			s.recordJobFinished(req)
			slog.Info("failed to create server", "model", req.model.ShortName, "error", err)
			req.errCh <- err
			s.loadedMu.Unlock()
			return false
		}

		s.activeLoading = llama
		s.activeLoadingSplitMode = resolvedSplitMode
		s.pruneCache()
	} else {
		resolvedSplitMode = s.activeLoadingSplitMode
		wantPath := req.model.ModelPath
		if wantPath == "" {
			wantPath = req.model.ShortName
		}
		if s.activeLoading.ModelPath() != wantPath {
			panic(fmt.Errorf("attempting to load different model after eviction (original %v new %v)", s.activeLoading.ModelPath(), wantPath))
		}
	}

	s.loadedMu.Unlock()

	systemTotalMemory := systemInfo.TotalMemory
	systemFreeMemory := systemInfo.FreeMemory
	systemSwapFreeMemory := systemInfo.FreeSwap
	slog.Info("system memory", "total", format.HumanBytes2(systemTotalMemory), "free", format.HumanBytes2(systemFreeMemory), "free_swap", format.HumanBytes2(systemSwapFreeMemory))

	for _, gpu := range loadGpus {
		available := gpu.FreeMemory - envconfig.GpuOverhead() - gpu.MinimumMemory()
		if gpu.FreeMemory < envconfig.GpuOverhead()+gpu.MinimumMemory() {
			available = 0
		}
		slog.Info("gpu memory", "id", gpu.ID, "library", gpu.Library,
			"available", format.HumanBytes2(available),
			"free", format.HumanBytes2(gpu.FreeMemory),
			"minimum", format.HumanBytes2(gpu.MinimumMemory()),
			"overhead", format.HumanBytes2(envconfig.GpuOverhead()))
	}

	loadCtx, cancelLoad := s.sharedModelLoadContext(req)
	s.recordJobLoading(req, gpusForPlacement(loadGpus, launchOpts))
	gpuIDs, err := llama.Load(loadCtx, systemInfo, loadGpus, requireFull)
	if err != nil {
		cancelLoad()
		if errors.Is(err, llm.ErrLoadRequiredFull) {
			if !requireFull {
				// No other models loaded, yet we still don't fit, so report an error
				s.recordJobFinished(req)
				slog.Info("model is too large for system memory", "requireFull", requireFull)
				if active := s.takeActiveLoading(); active != nil {
					active.Close()
				}
				select {
				case req.errCh <- err:
				default:
				}
				return false
			}
			s.clearJobLoadingSilent(req)
			return true
		}

		slog.Info("Load failed", "model", req.model.ModelPath, "error", err)
		if active := s.takeActiveLoading(); active != nil {
			active.Close()
		}

		s.loadedMu.Lock()
		loadedCount := s.totalLoadedRunnersLocked()
		s.loadedMu.Unlock()
		otherLoaded := loadedCount > 0
		if !req.oomRetryAttempted && llm.IsOutOfMemory(err) {
			if oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch, ok := req.reduceAutoNumCtxForLoadOOM(f, kvParallelScale, completion, systemInfo, loadGpus, launchOpts); ok {
				req.oomRetryAttempted = true
				s.clearJobLoadingSilent(req)
				slog.Warn("llama-server load failed; reducing automatic context and retrying once",
					"model", req.model.ModelPath,
					"old_num_ctx", oldNumCtx,
					"effective_num_ctx", effectiveNumCtx,
					"new_num_ctx", newNumCtx,
					"old_num_batch", oldNumBatch,
					"new_num_batch", newNumBatch,
					"loaded_count", loadedCount,
					"evict_all", otherLoaded,
					"error", err)
				return true
			}
		}
		if otherLoaded && !req.oomRetryAttempted && llm.IsOutOfMemory(err) {
			req.oomRetryAttempted = true
			s.clearJobLoadingSilent(req)
			slog.Warn("llama-server load failed; evicting all other models and retrying once", "model", req.model.ModelPath, "error", err)
			return true
		}

		s.recordJobFinished(req)
		select {
		case req.errCh <- err:
		default:
		}
		return false
	}
	logTemplateSelection(req.model)

	// Determine if we have discrete GPUs which we should monitor VRAM usage on during shutdown
	discreteGPUs := false
iGPUScan:
	for _, devid := range gpuIDs {
		for _, dev := range loadGpus {
			if dev.DeviceID == devid {
				if !dev.Integrated {
					discreteGPUs = true
					break iGPUScan
				}
			}
		}
	}

	totalSize, vramSize := llama.MemorySize()
	trainContext := modelTrainContext(f)
	if effectiveNumCtx := llama.ContextLength(); req.model.ModelPath != "" && effectiveNumCtx > 0 {
		req.opts.NumCtx = effectiveNumCtx
	}
	runnerName := req.model.Runner
	if req.model.IsMLX() && runnerName == "" {
		runnerName = manifest.RunnerMLX
	} else if llm.IsLlamaCPP(llama) {
		// The loaded process is authoritative: a llama.cpp server may serve
		// the model even when the manifest metadata says ggml.
		runnerName = manifest.RunnerLlamaCPP
	}
	reservedVRAM := make(map[ml.DeviceID]uint64, len(gpuIDs))
	for _, devID := range gpuIDs {
		if actual := llama.VRAMByGPU(devID); actual > 0 {
			reservedVRAM[devID] = actual
		} else if vramSize > 0 && len(gpuIDs) > 0 {
			reservedVRAM[devID] = vramSize / uint64(len(gpuIDs))
		}
	}
	runnerSplitMode := effectiveRunnerSplitMode(gpuIDs, s.SplitMode())
	if resolvedSplitMode != "" && len(gpuIDs) > 1 {
		runnerSplitMode = resolvedSplitMode
	} else if resolvedSplitMode == "tp" {
		runnerSplitMode = "tp"
	}
	runner := &runnerRef{
		modelPath:       req.model.ModelPath,
		modelKey:        schedulerModelKey(req.model),
		llama:           llama,
		Options:         &req.opts,
		sessionDuration: sessionDuration,
		gpus:            gpuIDs,
		reservedVRAM:    reservedVRAM,
		splitMode:       runnerSplitMode,
		discreteGPUs:    discreteGPUs,
		runner:          runnerName,
		totalSize:       totalSize,
		vramSize:        vramSize,
		loading:         true,
		inFlightPending: 1,
		pid:             llama.Pid(),
		numCtxAuto:      req.numCtxAuto,
		numBatchAuto:    req.numBatchAuto,
		useMMapAuto:     req.useMMapAuto,
		contextShift:    req.model.ModelPath != "" && launchContextShift(req.shift, req.model),
		trainContext:    trainContext,
	}
	runner.model.Store(req.model)
	runner.startupLoading.Store(true)
	runner.numParallel = numParallel
	if finalPredictedCtx > 0 {
		runner.kvTotalTokens = finalPredictedCtx
	} else if f != nil {
		runner.kvTotalTokens = s.resolvePagedKVPoolTokens(req.opts.NumCtx, f, loadGpus, kvParallelScale, completion)
	}
	if fitted, ok := llama.(interface {
		FittedParallel() int
		FittedKVPoolTokens() int
	}); ok {
		if fp := fitted.FittedParallel(); fp > 0 {
			runner.numParallel = fp
		}
		if fc := fitted.FittedKVPoolTokens(); fc > 0 {
			runner.kvTotalTokens = fc
		}
	}
	runner.recordPrefixHashesLocked(req.prefixHashes)
	runner.refMu.Lock() // hold lock until running or aborted

	var staleRunners []*runnerRef
	s.loadedMu.Lock()
	if !req.spawningReplica {
		for _, existing := range s.loaded[runner.modelKey] {
			if slices.Equal(existing.gpus, runner.gpus) {
				staleRunners = append(staleRunners, existing)
			}
		}
		for _, stale := range staleRunners {
			s.removeLoadedRunnerLocked(stale)
		}
	}
	s.activeLoading = nil
	s.activeLoadingSplitMode = ""
	s.addLoadedRunnerLocked(runner)
	slog.Info("loaded runners", "models", len(s.loaded), "replicas", s.totalLoadedRunnersLocked())
	s.loadedMu.Unlock()

	for _, oldRunner := range staleRunners {
		slog.Warn("model replica on same GPU was still loaded", "old_runner", oldRunner, "new_runner", runner)
		oldRunner.refMu.Lock()
		oldRunner.unload()
		oldRunner.refMu.Unlock()
	}

	req.assignedRunner = runner
	go func() {
		defer cancelLoad()
		defer runner.refMu.Unlock()
		if err = llama.WaitUntilRunning(loadCtx); err != nil {
			runner.inFlightPending = 0
			runner.loading = false
			runner.startupLoading.Store(false)
			s.recordJobFinished(req)
			slog.Error("error loading llama server", "error", err)
			select {
			case req.errCh <- err:
			default:
			}
			slog.Debug("triggering expiration for failed load", "runner", runner)
			s.expiredCh <- runner
			return
		}
		slog.Debug("finished setting up", "runner", runner)
		if runner.pid < 0 {
			runner.pid = llama.Pid()
		}
		runner.inFlightPending = 0
		runner.loading = false
		runner.startupLoading.Store(false)
		if provider, ok := llama.(llm.KVPagedStatsProvider); ok {
			if st, valid := provider.FetchKVPagedStats(loadCtx); valid {
				runner.applyKVPagedStatsLocked(st)
			}
		}
		if req.ctx.Err() != nil {
			s.recordJobFinished(req)
			select {
			case req.errCh <- req.ctx.Err():
			default:
			}
			grace := time.Duration(0)
			loadedNumCtx := 0
			if runner.Options != nil {
				loadedNumCtx = runner.Options.NumCtx
			}
			if s.hasCompatibleLiveWaiterForLoad(runner.modelKey, loadedNumCtx, req) {
				grace = 5 * time.Second
			}
			s.armIdleRunnerExpirationLocked(runner, grace)
			s.notifySchedulerWake()
			return
		}
		runner.refCount++
		runner.reserveKVForRequestLocked(req)
		repID := runner.replicaID
		gpuLabels := formatDeviceIDLabels(runner.gpus)
		inFlight := int(runner.activeLoadLocked())
		slots := runner.numParallel
		s.recordJobStarted(req, repID, gpuLabels, inFlight, slots)
		go func() {
			<-req.ctx.Done()
			s.recordJobFinished(req)
			slog.Debug("context for request finished")
			s.finishedReqCh <- req
		}()
		req.successCh <- runner
	}()

	return false
}

func (req *LlmRequest) reduceAutoNumCtxForLoadOOM(f *gguf.Model, numParallel int, completion bool, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, launchOpts api.Options) (oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch int, ok bool) {
	if !req.numCtxAuto {
		return 0, 0, 0, 0, 0, false
	}

	oldNumCtx = req.opts.NumCtx
	oldNumBatch = req.opts.NumBatch
	effectiveNumCtx = oldNumCtx
	if f != nil {
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 && effectiveNumCtx > trainCtx {
			effectiveNumCtx = trainCtx
		}
	}

	newNumCtx, ok = nextLowerAutoNumCtx(effectiveNumCtx)
	if !ok || newNumCtx >= oldNumCtx {
		return 0, 0, 0, 0, 0, false
	}

	req.opts.NumCtx = newNumCtx
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	fa := llm.LlamaServerFlashAttention(gpus)
	predictedVRAM := llm.PredictServerVRAMWithFA(req.model.ModelPath, f, predictedCtx, fa)
	available, _, _ := availableMemoryForPlacement(systemInfo, gpus, launchOpts)
	req.applyAutomaticGenerationBatch(completion, predictedCtx, predictedVRAM, available, fa, gpus)
	newNumBatch = req.opts.NumBatch
	return oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch, true
}

func (s *Scheduler) takeActiveLoading() llm.LlamaServer {
	s.loadedMu.Lock()
	active := s.activeLoading
	s.activeLoading = nil
	s.activeLoadingSplitMode = ""
	s.loadedMu.Unlock()
	return active
}

func explicitPartialGPUOffload(opts api.Options, f *gguf.Model) bool {
	if opts.NumGPU <= 0 || f == nil {
		return false
	}

	return uint64(opts.NumGPU) < f.KV().BlockCount()+1
}

func effectiveLlamaServerContext(numCtx int, f *gguf.Model, numParallel int) int {
	return effectiveModelContext(numCtx, f) * max(numParallel, 1)
}

const (
	llamaServerGenerationBatchDefault     = 512
	llamaServerGenerationBatchConstrained = 256
	llamaServerGenerationBatchMedium      = 1024
	llamaServerGenerationBatchLarge       = 2048

	llamaServerGenerationBatchMediumHeadroomPercent = 75
	llamaServerGenerationBatchLargeHeadroomPercent  = 60
)

func (req *LlmRequest) applyAutomaticGenerationBatch(completion bool, effectiveCtx int, predictedVRAM, availableMemory uint64, flashAttention ml.FlashAttentionType, gpus []ml.DeviceInfo) {
	if !completion || !req.numBatchAuto {
		return
	}

	req.opts.NumBatch = automaticGenerationBatch(effectiveCtx, predictedVRAM, availableMemory, flashAttention, gpus)
}

func automaticGenerationBatch(effectiveCtx int, predictedVRAM, availableMemory uint64, flashAttention ml.FlashAttentionType, gpus []ml.DeviceInfo) int {
	if flashAttention == ml.FlashAttentionDisabled && hasCUDADevice(gpus) {
		if constrainedCUDAWithoutFlashAttention(effectiveCtx, gpus) {
			return llamaServerGenerationBatchConstrained
		}
		return llamaServerGenerationBatchDefault
	}

	batch := generationBatchForContext(effectiveCtx)
	for batch > llamaServerGenerationBatchDefault && !generationBatchFits(batch, predictedVRAM, availableMemory) {
		batch = nextLowerGenerationBatch(batch)
	}
	return batch
}

func hasCUDADevice(gpus []ml.DeviceInfo) bool {
	return slices.ContainsFunc(gpus, func(gpu ml.DeviceInfo) bool {
		return gpu.Library == "CUDA"
	})
}

func constrainedCUDAWithoutFlashAttention(effectiveCtx int, gpus []ml.DeviceInfo) bool {
	if effectiveCtx <= 4096 {
		return false
	}
	return slices.ContainsFunc(gpus, func(gpu ml.DeviceInfo) bool {
		if gpu.Library != "CUDA" {
			return false
		}
		memory := gpu.FreeMemory
		if memory == 0 || (gpu.TotalMemory > 0 && gpu.TotalMemory < memory) {
			memory = gpu.TotalMemory
		}
		return memory > 0 && memory <= 8*format.GibiByte
	})
}

func generationBatchForContext(effectiveCtx int) int {
	switch {
	case effectiveCtx > 32768:
		return llamaServerGenerationBatchLarge
	case effectiveCtx > 4096:
		return llamaServerGenerationBatchMedium
	default:
		return llamaServerGenerationBatchDefault
	}
}

func generationBatchFits(batch int, predictedVRAM, availableMemory uint64) bool {
	if predictedVRAM == 0 || availableMemory == 0 {
		return true
	}

	threshold := availableMemory * 80 / 100
	if predictedVRAM > threshold {
		return false
	}
	if !generationBatchHasHeadroom(batch, predictedVRAM, availableMemory) {
		return false
	}

	return llm.LlamaServerBatchMemory(batch) <= threshold-predictedVRAM
}

func generationBatchHasHeadroom(batch int, predictedVRAM, availableMemory uint64) bool {
	switch {
	case batch >= llamaServerGenerationBatchLarge:
		return predictedVRAM <= availableMemory*llamaServerGenerationBatchLargeHeadroomPercent/100
	case batch >= llamaServerGenerationBatchMedium:
		return predictedVRAM <= availableMemory*llamaServerGenerationBatchMediumHeadroomPercent/100
	default:
		return true
	}
}

func nextLowerGenerationBatch(batch int) int {
	switch {
	case batch > llamaServerGenerationBatchMedium:
		return llamaServerGenerationBatchMedium
	default:
		return llamaServerGenerationBatchDefault
	}
}

func nextLowerAutoNumCtx(numCtx int) (int, bool) {
	switch {
	case numCtx > 32768:
		return 32768, true
	case numCtx > 4096:
		return 4096, true
	default:
		return 0, false
	}
}

func availableMemoryForLoad(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo) (available, gpuFree uint64, systemLimited bool) {
	var sharedGPUFree uint64
	var discreteGPUFree uint64
	for _, gpu := range gpus {
		gpuFree += gpu.FreeMemory
		if gpu.Integrated {
			sharedGPUFree += gpu.FreeMemory
		} else {
			discreteGPUFree += gpu.FreeMemory
		}
	}

	// On iGPUs, GPU free memory can be a static or slowly refreshed device
	// baseline. updateFreeSpace has already subtracted known Ollama runner
	// allocations from that baseline. Current system free memory is a separate
	// live measurement that already includes those loaded runners, so use the
	// smaller value for shared-memory GPUs without discounting discrete VRAM.
	if systemInfo.FreeMemory > 0 && sharedGPUFree > 0 && systemInfo.FreeMemory < sharedGPUFree {
		return discreteGPUFree + systemInfo.FreeMemory, gpuFree, true
	}

	return gpuFree, gpuFree, false
}

func availableMemoryForPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, opts api.Options) (available, gpuFree uint64, systemLimited bool) {
	placementGpus := gpusForPlacement(gpus, opts)
	if len(placementGpus) == 1 && opts.MainGPU != nil {
		gpuFree = placementGpus[0].FreeMemory
		available = availableMemoryForGPU(systemInfo, placementGpus[0])
		systemLimited = available < gpuFree
		return available, gpuFree, systemLimited
	}

	return availableMemoryForLoad(systemInfo, placementGpus)
}

func gpusForPlacement(gpus []ml.DeviceInfo, opts api.Options) []ml.DeviceInfo {
	if opts.MainGPU != nil && *opts.MainGPU >= 0 && *opts.MainGPU < len(gpus) {
		return []ml.DeviceInfo{gpus[*opts.MainGPU]}
	}

	return gpus
}

func selectLlamaServerPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, predictedVRAM uint64, opts api.Options) ([]ml.DeviceInfo, api.Options) {
	launchOpts := opts
	if len(gpus) <= 1 || opts.NumGPU == 0 {
		return gpus, launchOpts
	}

	groups := ml.ByLibrary(gpus)
	if len(groups) == 0 {
		return gpus, launchOpts
	}

	if opts.MainGPU != nil {
		gpu, available, ok := bestExplicitMainGPU(systemInfo, groups, *opts.MainGPU)
		if !ok {
			selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
			slog.Warn("requested main_gpu is outside the selected GPU group; passing value through to llama-server",
				"main_gpu", *opts.MainGPU,
				"gpu_count", len(selected))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts
		}

		selected, launchOpts := singleLlamaServerGPUPlacement(gpu, launchOpts)
		slog.Info("selecting requested single GPU for llama-server model",
			"requested_main_gpu", *opts.MainGPU,
			"main_gpu", *launchOpts.MainGPU,
			"id", gpu.ID,
			"filter_id", gpu.FilterID,
			"library", gpu.Library,
			"name", gpu.Name,
			"description", gpu.Description,
			"integrated", gpu.Integrated,
			"available", format.HumanBytes2(available))
		logSelectedGPUGroup(gpus, selected)
		return selected, launchOpts
	}

	if !envconfig.SchedSpread() && predictedVRAM > 0 {
		gpu, available, ok := bestSingleGPUFit(systemInfo, groups, predictedVRAM)
		if ok {
			selected, launchOpts := singleLlamaServerGPUPlacement(gpu, launchOpts)
			slog.Info("selecting single GPU for llama-server model",
				"main_gpu", *launchOpts.MainGPU,
				"id", gpu.ID,
				"filter_id", gpu.FilterID,
				"library", gpu.Library,
				"name", gpu.Name,
				"description", gpu.Description,
				"integrated", gpu.Integrated,
				"predicted", format.HumanBytes2(predictedVRAM),
				"available", format.HumanBytes2(available))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts
		}
	}

	selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
	logSelectedGPUGroup(gpus, selected)
	return selected, launchOpts
}

func singleLlamaServerGPUPlacement(gpu ml.DeviceInfo, opts api.Options) ([]ml.DeviceInfo, api.Options) {
	mainGPU := 0
	opts.MainGPU = &mainGPU
	return []ml.DeviceInfo{gpu}, opts
}

func bestExplicitMainGPU(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, mainGPU int) (gpu ml.DeviceInfo, available uint64, ok bool) {
	if mainGPU < 0 {
		return ml.DeviceInfo{}, 0, false
	}

	for _, group := range groups {
		if mainGPU >= len(group) {
			continue
		}
		candidate := group[mainGPU]
		candidateAvailable := availableMemoryForGPU(systemInfo, candidate)
		if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
			gpu = candidate
			available = candidateAvailable
			ok = true
		}
	}

	return gpu, available, ok
}

func bestSingleGPUFit(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, predictedVRAM uint64) (gpu ml.DeviceInfo, available uint64, ok bool) {
	for _, group := range groups {
		for _, candidate := range group {
			candidateAvailable := availableMemoryForGPU(systemInfo, candidate)
			if predictedVRAM > candidateAvailable*80/100 {
				continue
			}
			if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
				gpu = candidate
				available = candidateAvailable
				ok = true
			}
		}
	}

	return gpu, available, ok
}

func betterPlacementGPU(candidate ml.DeviceInfo, candidateAvailable uint64, current ml.DeviceInfo, currentAvailable uint64) bool {
	if candidate.Integrated != current.Integrated {
		return !candidate.Integrated
	}

	return candidateAvailable > currentAvailable
}

func bestGPUGroupByAvailableMemory(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo) []ml.DeviceInfo {
	var best []ml.DeviceInfo
	var bestAvailable uint64
	for _, group := range groups {
		available, _, _ := availableMemoryForLoad(systemInfo, group)
		if best == nil || betterPlacementGroup(group, available, best, bestAvailable) {
			best = group
			bestAvailable = available
		}
	}

	return best
}

func betterPlacementGroup(candidate []ml.DeviceInfo, candidateAvailable uint64, current []ml.DeviceInfo, currentAvailable uint64) bool {
	candidateDiscrete := hasDiscreteGPU(candidate)
	currentDiscrete := hasDiscreteGPU(current)
	if candidateDiscrete != currentDiscrete {
		return candidateDiscrete
	}

	return candidateAvailable > currentAvailable
}

func hasDiscreteGPU(gpus []ml.DeviceInfo) bool {
	for _, gpu := range gpus {
		if !gpu.Integrated {
			return true
		}
	}
	return false
}

func availableMemoryForGPU(systemInfo ml.SystemInfo, gpu ml.DeviceInfo) uint64 {
	if gpu.Integrated && systemInfo.FreeMemory > 0 && systemInfo.FreeMemory < gpu.FreeMemory {
		return systemInfo.FreeMemory
	}

	return gpu.FreeMemory
}

func logSelectedGPUGroup(all, selected []ml.DeviceInfo) {
	if len(selected) == 0 || len(selected) == len(all) {
		return
	}

	slog.Info("selecting GPU backend for llama-server model",
		"library", selected[0].Library,
		"gpu_count", len(selected),
		"available_gpu_count", len(all))
}

func (s *Scheduler) applyLlamaServerMmapDefaults(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, f *gguf.Model, numParallel int) api.Options {
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	predictedVRAM := llm.PredictServerVRAMWithFA(req.model.ModelPath, f, predictedCtx, llm.LlamaServerFlashAttention(gpus))
	availableVRAM, _, _ := availableMemoryForPlacement(systemInfo, gpus, launchOpts)

	if reason := disableMmapDefaultReason(runtime.GOOS, req.opts, gpus, f.KV().BlockCount(), predictedVRAM, availableVRAM); reason != "" {
		useMmap := false
		req.opts.UseMMap = &useMmap
		req.useMMapAuto = true
		slog.Info("disabling mmap for llama-server load by default",
			"model", req.model.ModelPath,
			"reason", reason)
	} else {
		s.maybeDisableMmapForHostPressure(req, launchOpts, systemInfo, gpus, f, numParallel)
	}

	launchOpts.UseMMap = req.opts.UseMMap
	return launchOpts
}

func disableMmapDefaultReason(goos string, opts api.Options, gpus []ml.DeviceInfo, blockCount, predictedVRAM, availableVRAM uint64) string {
	if opts.UseMMap != nil {
		return ""
	}
	if opts.NumGPU == 0 || len(gpus) == 0 || allDevicesLibrary(gpus, "cpu") {
		return "cpu"
	}
	if goos == "windows" && hasDeviceLibrary(gpus, "cuda") {
		return "windows_cuda"
	}
	if hasDeviceLibrary(gpus, "metal") {
		if opts.NumGPU > 0 && blockCount > 0 && uint64(opts.NumGPU) < blockCount+1 {
			return "metal_partial_offload"
		}
		if opts.NumGPU < 0 && predictedVRAM > 0 && availableVRAM > 0 && predictedVRAM > availableVRAM {
			return "metal_partial_offload"
		}
	}
	return ""
}

func hasDeviceLibrary(gpus []ml.DeviceInfo, library string) bool {
	for _, gpu := range gpus {
		if strings.EqualFold(gpu.Library, library) {
			return true
		}
	}
	return false
}

func allDevicesLibrary(gpus []ml.DeviceInfo, library string) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, gpu := range gpus {
		if !strings.EqualFold(gpu.Library, library) {
			return false
		}
	}
	return true
}

func (s *Scheduler) maybeDisableMmapForHostPressure(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, f *gguf.Model, numParallel int) {
	modelSize := modelFileSize(req.model.modelPaths()...)
	loadedMmapSize := s.loadedMmapModelSizeLocked()
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	predictedVRAM := llm.PredictServerVRAMWithFA(req.model.ModelPath, f, predictedCtx, llm.LlamaServerFlashAttention(gpus))
	availableVRAM, _, _ := availableMemoryForPlacement(systemInfo, gpus, launchOpts)
	placementGpus := gpusForPlacement(gpus, launchOpts)

	if !disableMmapForHostPressure(runtime.GOOS, req.opts, systemInfo, placementGpus, modelSize, loadedMmapSize, predictedVRAM, availableVRAM) {
		return
	}

	useMmap := false
	req.opts.UseMMap = &useMmap
	req.useMMapAuto = true
	slog.Info("disabling mmap for llama-server load due to host memory pressure",
		"model", req.model.ModelPath,
		"model_size", format.HumanBytes2(modelSize),
		"loaded_mmap_size", format.HumanBytes2(loadedMmapSize),
		"headroom", format.HumanBytes2(mmapHostPressureHeadroom(systemInfo.TotalMemory)),
		"system_free", format.HumanBytes2(systemInfo.FreeMemory),
		"system_total", format.HumanBytes2(systemInfo.TotalMemory),
		"predicted_vram", format.HumanBytes2(predictedVRAM),
		"available_vram", format.HumanBytes2(availableVRAM),
	)
}

func disableMmapForHostPressure(goos string, opts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelSize, loadedMmapSize, predictedVRAM, availableVRAM uint64) bool {
	if opts.UseMMap != nil || goos != "linux" || modelSize == 0 || systemInfo.FreeMemory == 0 || !allDiscreteGPUs(gpus) {
		return false
	}

	// Only back off mmap when we still expect the model to fit on discrete GPU.
	// If VRAM is already tight, disabling mmap can make partial CPU offload
	// worse by turning file-backed mappings into anonymous memory.
	if predictedVRAM == 0 || availableVRAM == 0 || predictedVRAM > availableVRAM*80/100 {
		return false
	}

	pressure := modelSize + loadedMmapSize + mmapHostPressureHeadroom(systemInfo.TotalMemory)
	return systemInfo.FreeMemory < pressure
}

func allDiscreteGPUs(gpus []ml.DeviceInfo) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, gpu := range gpus {
		if gpu.Integrated {
			return false
		}
	}
	return true
}

func mmapHostPressureHeadroom(totalMemory uint64) uint64 {
	if totalMemory == 0 {
		return 8 * format.GigaByte
	}
	return max(8*format.GigaByte, totalMemory/10)
}

func modelFileSize(paths ...string) uint64 {
	var size uint64
	for _, path := range paths {
		if path == "" {
			continue
		}
		info, err := os.Stat(path)
		if err != nil || info.Size() < 0 || uint64(info.Size()) > math.MaxUint64-size {
			return 0
		}
		size += uint64(info.Size())
	}
	return size
}

func (s *Scheduler) loadedMmapModelSizeLocked() uint64 {
	var total uint64
	seenKeys := make(map[string]bool, len(s.loaded))
	for _, r := range s.allLoadedRunnersLocked() {
		if !runnerUsesMmap(r) {
			continue
		}
		m := r.model.Load()
		if m == nil {
			continue
		}
		if m.IsMLX() {
			// MLX host-backed tables are sparsely accessed. Neither their
			// mapped size nor GPU allocation estimates llama.cpp mmap pressure.
			continue
		}
		// File-backed mmap pages of the same model are shared in the OS page cache across replicas.
		key := schedulerModelKey(m)
		if key != "" && seenKeys[key] {
			continue
		}
		if key != "" {
			seenKeys[key] = true
		}
		if size := modelFileSize(m.modelPaths()...); size > 0 {
			total += size
		} else {
			total += r.totalSize
		}
	}
	return total
}

func runnerUsesMmap(r *runnerRef) bool {
	if r == nil || r.Options == nil || r.Options.UseMMap == nil {
		return true
	}
	return *r.Options.UseMMap
}

func (s *Scheduler) updateFreeSpace(allGpus []ml.DeviceInfo) {
	if len(allGpus) == 0 {
		return
	}
	predMap := map[ml.DeviceID]uint64{} // Sum up the total predicted usage per GPU for all runners
	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()
	for _, r := range runners {
		if r.refMu.TryLock() {
			if r.llama != nil {
				for _, gpu := range allGpus {
					used := r.llama.VRAMByGPU(gpu.DeviceID)
					if res := r.reservedVRAM[gpu.DeviceID]; res > used {
						used = res
					}
					used = r.effectiveMappedVRAMForGPULocked(gpu.DeviceID, used)
					predMap[gpu.DeviceID] += used
				}
			} else {
				slog.Warn("unexpected nil runner reference, memory prediction may be incorrect")
			}
			r.refMu.Unlock()
		} else if !r.unloading.Load() && r.model.Load() != nil {
			// Runner is mid-startup holding refMu; rely on immutable reservedVRAM snapshot.
			for _, gpu := range allGpus {
				predMap[gpu.DeviceID] += r.reservedVRAM[gpu.DeviceID]
			}
		}
	}

	// Now that we've summed up all the GPU usage predictions across all the loaded runners, update the gpu list
	for i := range allGpus {
		if p, ok := predMap[allGpus[i].DeviceID]; ok {
			slog.Debug("gpu reported", "gpu", allGpus[i].ID, "library", allGpus[i].Library, "available", format.HumanBytes2(allGpus[i].FreeMemory))
			if p > allGpus[i].TotalMemory {
				// Shouldn't happen
				slog.Warn("predicted usage exceeds VRAM", "gpu", allGpus[i].ID, "totalMemory", allGpus[i].TotalMemory, "predicted", p)
				allGpus[i].FreeMemory = 0
			} else if (allGpus[i].TotalMemory - p) < allGpus[i].FreeMemory { // predicted free is smaller than reported free, use it
				// TODO maybe we should just always trust our numbers, since cuda's free memory reporting is laggy
				// and we might unload models we didn't actually need to.  The risk is if some other GPU intensive app is loaded
				// after we start our first runner, then we'll never account for that, so picking the smallest free value seems prudent.
				allGpus[i].FreeMemory = allGpus[i].TotalMemory - p
			}
			slog.Debug("updated VRAM based on existing loaded models", "gpu", allGpus[i].ID, "library", allGpus[i].Library, "total", format.HumanBytes2(allGpus[i].TotalMemory), "available", format.HumanBytes2(allGpus[i].FreeMemory))
		}
	}
}

// TODO consolidate sched_types.go
type runnerRef struct {
	refMu           sync.Mutex
	refCount        uint // prevent unloading if > 0
	inFlightPending uint // reserved during initial WaitUntilRunning
	unloaded        bool
	startupLoading  atomic.Bool
	unloading       atomic.Bool
	sched           *Scheduler

	replicaID    int
	llama        llm.LlamaServer
	pid          int
	loading      bool                    // True only during initial load, then false forever
	gpus         []ml.DeviceID           // Recorded at time of provisioning
	reservedVRAM map[ml.DeviceID]uint64  // Immutable post-provision per-GPU VRAM reservation
	discreteGPUs bool                    // True if all devices are discrete GPUs - used to skip VRAM recovery check for iGPUs
	runner       string
	vramSize     uint64
	totalSize    uint64
	splitMode    string

	// Prefix locality & KV page/token accounting
	prefixSet           map[uint64]bool
	prefixOrder         []uint64
	kvTotalTokens       int
	kvUsedTokens        int
	kvFreeTokens        int
	kvReservedTokens    int
	kvRadixCachedTokens int
	kvRadixHitTokens    uint64
	kvL2HitTokens       uint64
	kvL2CachedBytes     uint64
	kvLiveTelemetry     bool
	kvFreeAuthoritative bool

	// VMM 5-tier page table & anti-thrash residency quantum tracking
	vramLiveTelemetry    bool
	vramStatus           llm.VRAMStatus
	vramUnmappedDelta    uint64
	vramReclaimableBytes uint64
	weightsParkedBytes     uint64
	measuredPCIeBytesPerMS float64
	lastWakeDuration       time.Duration
	residencyHoldUntil     time.Time

	sessionDuration time.Duration
	expireTimer     *time.Timer
	expiresAt       time.Time

	// model is atomic so lookups can read it without contending on refMu.
	model        atomic.Pointer[Model]
	modelPath    string
	modelKey     string
	numParallel  int
	numCtxAuto   bool
	numBatchAuto bool
	useMMapAuto  bool
	contextShift bool
	trainContext int
	*api.Options
}

// The refMu must already be held when calling unload
func (runner *runnerRef) unload() {
	if runner.unloaded {
		return
	}
	runner.unloaded = true
	runner.unloading.Store(true)
	runner.startupLoading.Store(false)
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	if runner.llama != nil {
		runner.llama.Close()
	}
	runner.model.Store(nil)
	runner.Options = nil
	runner.gpus = nil
	runner.contextShift = false
}

func (runner *runnerRef) needsReload(ctx context.Context, req *LlmRequest) bool {
	return runner.reloadReason(ctx, req) != ""
}

// reloadReason returns why the loaded runner cannot serve req, or "" if it can.
func (runner *runnerRef) reloadReason(ctx context.Context, req *LlmRequest) string {
	slog.Debug("evaluating already loaded", "model", schedulerModelKey(req.model))
	runner.refMu.Lock()
	defer runner.refMu.Unlock()

	timeout := 10 * time.Second
	if runner.loading {
		timeout = 2 * time.Minute // Initial load can take a long time for big models on slow systems...
	}

	if runner.Options == nil {
		return "runner has no options"
	}

	// Don't reload runner if num_gpu=-1 was provided
	optsExisting := runner.Options.Runner
	optsNew := req.opts.Runner
	optsNew.NumCtx = effectiveContext(optsNew.NumCtx, runner.trainContext)
	runnerCap := max(optsExisting.NumCtx, runner.kvTotalTokens)
	if (runner.numCtxAuto && req.numCtxAuto) || (optsNew.NumCtx > 0 && optsNew.NumCtx <= runnerCap) {
		optsNew.NumCtx = optsExisting.NumCtx
	}
	if runner.numBatchAuto && req.numBatchAuto {
		optsNew.NumBatch = optsExisting.NumBatch
	}
	if runner.useMMapAuto && optsNew.UseMMap == nil {
		optsNew.UseMMap = optsExisting.UseMMap
	}
	if optsNew.NumGPU < 0 {
		optsExisting.NumGPU = -1
		optsNew.NumGPU = -1
	}

	if req.model.ModelPath != "" && resolveContextShift(req.shift, req.model) && !runner.contextShift {
		return "request needs context shift, which the loaded runner was launched without"
	}

	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	loaded := runner.model.Load()
	switch {
	case loaded == nil:
		return "no model loaded"
	case !reflect.DeepEqual(loaded.AdapterPaths, req.model.AdapterPaths):
		return "adapters changed"
	case !reflect.DeepEqual(loaded.ProjectorPaths, req.model.ProjectorPaths):
		return "projectors changed"
	case !loaded.IsMLX() && !reflect.DeepEqual(optsExisting, optsNew):
		return "runner options changed"
	}
	if err := runner.llama.Ping(ctx); err != nil {
		return "runner did not respond: " + err.Error()
	}

	return ""
}

// Free memory reporting on GPUs can lag for a while even after the runner
// exits, so we have to keep checking until we see the available memory recover,
// otherwise subsequent model loads will get far less layers loaded or worse
// case, may completely fall back to CPU mode.
// This routine must be called before the runner unloads so it can establish
// a before and after GPU memory allocation.  The returned channel
// will be notified when we're done waiting, or have timed out and should
// proceed anyway
func (s *Scheduler) waitForVRAMRecovery(runner *runnerRef, runners []ml.FilteredRunnerDiscovery) chan any {
	finished := make(chan any, 1)

	// CPU, Metal and iGPUs don't need checking, so no waiting required
	if len(runner.gpus) == 0 || !runner.discreteGPUs ||
		(len(runner.gpus) == 1 && runner.gpus[0].Library == "Metal") {
		finished <- struct{}{}
		slog.Debug("no need to wait for VRAM recovery", "runner", runner)
		return finished
	}
	start := time.Now()

	// Establish a baseline before we unload
	gpusBefore := s.getGpuFn(context.Background(), runners)
	var totalMemoryBefore, freeMemoryBefore uint64
	for _, gpu := range gpusBefore {
		totalMemoryBefore += gpu.TotalMemory
		freeMemoryBefore += gpu.FreeMemory
	}
	totalMemoryNow := totalMemoryBefore
	freeMemoryNow := freeMemoryBefore

	go func() {
		// typical convergence is 0.5-1.5s - If it takes too long to discover and converge, let the scheduler estimate VRAM usage
		ctx, cancel := context.WithTimeout(context.Background(), s.waitForRecovery)
		defer cancel()
		ticker := time.NewTicker(250 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				// Query GPUs, look for free to go back up
				gpusNow := s.getGpuFn(ctx, runners)
				totalMemoryNow = 0
				freeMemoryNow = 0
				for _, gpu := range gpusNow {
					totalMemoryNow += gpu.TotalMemory
					freeMemoryNow += gpu.FreeMemory
				}
				if freeMemoryNow > freeMemoryBefore {
					logutil.Trace("gpu VRAM convergence", "percent", int(float32(freeMemoryNow-freeMemoryBefore)/float32(runner.vramSize)*100))
				} else {
					logutil.Trace("gpu VRAM convergence", "percent", 0)
				}
				// If we're within ~75% of the estimated memory usage recovered, bail out
				if float32(freeMemoryNow-freeMemoryBefore) > float32(runner.vramSize)*0.75 {
					slog.Debug(fmt.Sprintf("gpu VRAM free memory converged after %0.2f seconds", time.Since(start).Seconds()), "free_before", format.HumanBytes2(freeMemoryBefore), "free_now", format.HumanBytes2(freeMemoryNow), "runner", runner)
					finished <- struct{}{}
					return
				}
			case <-ctx.Done():
				slog.Debug("gpu VRAM usage didn't recover within timeout", "seconds", time.Since(start).Seconds(), "free_before", format.HumanBytes2(freeMemoryBefore), "free_now", format.HumanBytes2(freeMemoryNow), "runner", runner)
				finished <- struct{}{}
				return
			}
		}
	}()
	return finished
}

// LogValue may run from goroutines that already hold refMu (see the scheduler
// debug logs), so the unload-mutable fields are read only under TryLock and
// omitted when the lock is contended.
func (runner *runnerRef) LogValue() slog.Value {
	if runner == nil {
		return slog.StringValue("nil")
	}
	modelID := runner.modelPath
	if modelID == "" {
		modelID = runner.modelKey
	}
	attrs := []slog.Attr{}
	if runner.refMu.TryLock() {
		if m := runner.model.Load(); m != nil {
			attrs = append(attrs, slog.String("name", m.Name))
		}
		if len(runner.gpus) > 0 {
			attrs = append(attrs,
				slog.Any("inference", slices.Clone(runner.gpus)),
			)
		}
		attrs = append(attrs, slog.Int("pid", runner.pid))
		if runner.Options != nil {
			attrs = append(attrs, slog.Int("num_ctx", runner.Options.NumCtx))
		}
		runner.refMu.Unlock()
	}
	attrs = append(attrs,
		slog.String("size", format.HumanBytes2(runner.totalSize)),
		slog.String("vram", format.HumanBytes2(runner.vramSize)),
		slog.Int("parallel", runner.numParallel),
		slog.String("model", modelID),
	)
	return slog.GroupValue(attrs...)
}

// Implements discover.RunnerDiscovery
func (runner *runnerRef) GetPort() int {
	if runner.llama != nil {
		return runner.llama.GetPort()
	}
	return -1
}

func (runner *runnerRef) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if runner.llama != nil {
		return runner.llama.GetDeviceInfos(ctx)
	}
	return nil
}

func (runner *runnerRef) GetActiveDeviceIDs() []ml.DeviceID {
	if runner.unloading.Load() {
		return nil
	}
	if runner.refMu.TryLock() {
		devs := slices.Clone(runner.gpus)
		runner.refMu.Unlock()
		return devs
	}
	if runner.unloading.Load() || runner.model.Load() == nil {
		return nil
	}
	devs := make([]ml.DeviceID, 0, len(runner.reservedVRAM))
	for devID := range runner.reservedVRAM {
		devs = append(devs, devID)
	}
	return devs
}

func (runner *runnerRef) HasExited() bool {
	if runner.llama != nil {
		return runner.llama.HasExited()
	}
	return true
}

type ByDurationAndName []*runnerRef

func (a ByDurationAndName) Len() int      { return len(a) }
func (a ByDurationAndName) Swap(i, j int) { a[i], a[j] = a[j], a[i] }
func (a ByDurationAndName) Less(i, j int) bool {
	// Primary sort by session duration (uint64 to handle negatives)
	d1 := uint64(a[i].sessionDuration)
	d2 := uint64(a[j].sessionDuration)
	if d1 != d2 {
		return d1 < d2
	}
	// Secondary sort by model key/path lex order
	n1 := a[i].modelPath
	if n1 == "" {
		n1 = a[i].modelKey
	}
	n2 := a[j].modelPath
	if n2 == "" {
		n2 = a[j].modelKey
	}
	return n1 < n2
}

// TODO - future consideration to pick runners based on size
// type BySize []*runnerRef
// func (a BySize) Len() int           { return len(a) }
// func (a BySize) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }
// func (a BySize) Less(i, j int) bool { return a[i].vramSize < a[j].vramSize }

// evictAllAndWait synchronously expires every currently loaded runner except
// the one being loaded (matched by modelKey) and waits for all unload events
// to drain. Returns false if the context was cancelled mid-wait so the caller
// can exit the scheduling loop. Used by the OOM retry path in processPending.
func (s *Scheduler) evictAllAndWait(ctx context.Context, keepKey string) bool {
	s.loadedMu.Lock()
	var runnersToExpire []*runnerRef
	for key, list := range s.loaded {
		if key == keepKey {
			continue
		}
		runnersToExpire = append(runnersToExpire, list...)
	}
	s.loadedMu.Unlock()

	if len(runnersToExpire) == 0 {
		return true
	}

	slog.Info("evicting all other loaded models for OOM retry", "count", len(runnersToExpire))
	for _, runner := range runnersToExpire {
		runner.refMu.Lock()
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		runner.sessionDuration = 0
		if runner.refCount <= 0 && runner.inFlightPending == 0 {
			s.expiredCh <- runner
		}
		runner.refMu.Unlock()
	}

	// Wait for every unload event. Each runner produces exactly one
	// unloadedCh signal when its cleanup finishes.
	for range runnersToExpire {
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler during evict-all wait")
			return false
		case <-s.unloadedCh:
		}
	}
	return true
}

func (s *Scheduler) expireRunnersForRuntimeOOM(model *Model, err error) {
	if !llm.IsOutOfMemory(err) {
		return
	}

	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()

	if len(runners) == 0 {
		return
	}

	slog.Warn("runtime OOM detected; expiring loaded models to clear memory before next request", "model", schedulerModelKey(model), "error", err)
	for _, runner := range runners {
		runner.refMu.Lock()
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		runner.sessionDuration = 0
		if runner.refCount <= 0 && runner.inFlightPending == 0 {
			s.expiredCh <- runner
		}
		runner.refMu.Unlock()
	}
}

func (s *Scheduler) findIdleRunnerExcludingModel(excludeKey string) *runnerRef {
	s.loadedMu.Lock()
	var runnerList []*runnerRef
	for key, list := range s.loaded {
		if key == excludeKey {
			continue
		}
		runnerList = append(runnerList, list...)
	}
	s.loadedMu.Unlock()
	if len(runnerList) == 0 {
		return nil
	}
	sort.Sort(ByDurationAndName(runnerList))
	for _, runner := range runnerList {
		runner.refMu.Lock()
		idle := runner.isIdleLocked()
		runner.refMu.Unlock()
		if idle {
			return runner
		}
	}
	return nil
}

// findRunnerToUnload finds a runner to unload to make room for a new model
func (s *Scheduler) findRunnerToUnload() *runnerRef {
	s.loadedMu.Lock()
	runnerList := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()
	if len(runnerList) == 0 {
		slog.Debug("no loaded runner to unload")
		return nil
	}

	// In the future we can enhance the algorithm to be smarter about picking the optimal runner to unload
	// e.g., if we have multiple options, will one make room for the request?
	sort.Sort(ByDurationAndName(runnerList))

	// First try to find a runner that's already idle
	for _, runner := range runnerList {
		runner.refMu.Lock()
		idle := runner.isIdleLocked()
		runner.refMu.Unlock()
		if idle {
			slog.Debug("found an idle runner to unload", "runner", runner)
			return runner
		}
	}
	// None appear idle, just wait for the one with the shortest duration
	slog.Debug("no idle runners, picking the shortest duration", "runner_count", len(runnerList), "runner", runnerList[0])
	return runnerList[0]
}

func (s *Scheduler) unloadAllRunners() {
	s.loadedMu.Lock()
	all := s.allLoadedRunnersLocked()
	runners := make([]llm.LlamaServer, 0, len(all)+1)
	if s.activeLoading != nil {
		slog.Debug("shutting down currently loading runner")
		runners = append(runners, s.activeLoading)
		s.activeLoading = nil
		s.activeLoadingSplitMode = ""
	}
	for _, runner := range all {
		if runner.llama != nil {
			slog.Debug("shutting down runner", "model", runner.modelKey)
			runners = append(runners, runner.llama)
		}
	}
	s.loadedMu.Unlock()

	var stops sync.WaitGroup
	for _, runner := range runners {
		stops.Go(func() { runner.Close() })
	}
	stops.Wait()
	s.clearActiveJobs()
}

func (s *Scheduler) expireRunner(model *Model) {
	modelKey := schedulerModelKey(model)
	var runners []*runnerRef

	s.loadedMu.Lock()
	if list, ok := s.loaded[modelKey]; ok {
		runners = append(runners, list...)
	} else if model != nil && model.Name != "" {
		for _, runner := range s.allLoadedRunnersLocked() {
			if m := runner.model.Load(); m != nil && m.Name == model.Name {
				runners = append(runners, runner)
			}
		}
	}
	s.loadedMu.Unlock()

	for _, runner := range runners {
		runner.refMu.Lock()
		runner.expiresAt = time.Now()
		if runner.expireTimer != nil {
			runner.expireTimer.Stop()
			runner.expireTimer = nil
		}
		runner.sessionDuration = 0
		if runner.refCount <= 0 && runner.inFlightPending == 0 {
			s.expiredCh <- runner
		}
		runner.refMu.Unlock()
	}
}

// loadedModel is a point-in-time snapshot of a loaded runner's state, safe to
// use without holding any scheduler locks.
type loadedModel struct {
	model         *Model
	runner        string
	size          int64
	sizeVRAM      int64
	contextLength int
	expiresAt     time.Time
	replicaID     int
	gpus          []string
	inFlight      int
	kvTotalTokens     int
	kvUsedTokens      int
	kvFreeTokens      int
	radixCachedTokens int
	radixHitTokens    uint64
	l2HitTokens       uint64
	l2CachedBytes     uint64
	splitMode         string
	vramVirtualBytes     uint64
	vramParkedBytes      uint64
	vramReclaimableBytes uint64
}

// loadedModels returns a snapshot of the currently loaded models for status
// reporting without exposing the scheduler's internal runner bookkeeping.
func (s *Scheduler) loadedModels() []loadedModel {
	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()

	pollCtx, cancel := context.WithTimeout(context.Background(), 250*time.Millisecond)
	defer cancel()

	// refMu must not be acquired while holding loadedMu: the expiration path
	// locks them in the opposite order.
	models := make([]loadedModel, 0, len(runners))
	for _, r := range runners {
		r.refreshKVTelemetry(pollCtx)
		r.refreshVRAMTelemetry(pollCtx)
		r.refMu.Lock()
		m := r.model.Load()
		if m == nil {
			// Unloaded after the snapshot above was taken
			r.refMu.Unlock()
			continue
		}
		gpus := make([]string, 0, len(r.gpus))
		for _, g := range r.gpus {
			if g.Library != "" && g.ID != "" {
				gpus = append(gpus, g.Library+":"+g.ID)
			} else if g.ID != "" {
				gpus = append(gpus, g.ID)
			} else if g.Library != "" {
				gpus = append(gpus, g.Library)
			}
		}
		kvTotal := r.totalKVTokensLocked()
		kvFree := r.freeKVTokensLocked()
		kvUsed := max(kvTotal-kvFree, 0)
		if r.kvFreeAuthoritative {
			kvUsed = min(max(r.kvUsedTokens, 0), kvTotal)
		}
		lm := loadedModel{
			model:             m,
			runner:            r.runner,
			size:              int64(r.totalSize),
			sizeVRAM:          int64(r.vramSize),
			expiresAt:         r.expiresAt,
			replicaID:         r.replicaID,
			gpus:              gpus,
			inFlight:          int(r.activeLoadLocked()),
			kvTotalTokens:     kvTotal,
			kvUsedTokens:      kvUsed,
			kvFreeTokens:      kvFree,
			radixCachedTokens: r.kvRadixCachedTokens,
			radixHitTokens:    r.kvRadixHitTokens,
			l2HitTokens:       r.kvL2HitTokens,
			l2CachedBytes:     r.kvL2CachedBytes,
			splitMode:         r.splitMode,
		}
		if r.llama != nil {
			lm.contextLength = r.llama.ContextLength()
			total, vram := r.llama.MemorySize()
			mappedVRAM := r.effectiveMappedVRAMLocked(vram)
			lm.sizeVRAM = int64(mappedVRAM)
			lm.vramVirtualBytes = vram
			if total == vram {
				lm.size = int64(mappedVRAM)
			} else if vram > mappedVRAM && total > (vram-mappedVRAM) {
				lm.size = int64(total - (vram - mappedVRAM))
			} else {
				lm.size = int64(total)
			}
		} else {
			mappedVRAM := r.effectiveMappedVRAMLocked(r.vramSize)
			lm.sizeVRAM = int64(mappedVRAM)
			lm.vramVirtualBytes = r.vramSize
			if r.totalSize == r.vramSize {
				lm.size = int64(mappedVRAM)
			} else if r.vramSize > mappedVRAM && r.totalSize > (r.vramSize-mappedVRAM) {
				lm.size = int64(r.totalSize - (r.vramSize - mappedVRAM))
			}
		}
		lm.vramParkedBytes = r.weightsParkedBytes
		lm.vramReclaimableBytes = r.vramReclaimableBytes
		// The scheduler waits to set expiresAt, so a model that is still
		// loading may have the zero value. Estimate expiration from the
		// session duration instead.
		if lm.expiresAt.IsZero() {
			lm.expiresAt = time.Now().Add(r.sessionDuration)
		}
		r.refMu.Unlock()
		models = append(models, lm)
	}
	return models
}
