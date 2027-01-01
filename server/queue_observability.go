package server

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

type requestOriginMetaKey struct{}

type requestOriginMeta struct {
	reqID         string
	clientIP      string
	endpoint      string
	completedHTTP atomic.Bool
	httpStatus    atomic.Int32
}

var globalIngressReqSeq atomic.Uint64

// WithRequestOriginMeta attaches request origin correlation metadata (ID, peer IP, and original HTTP endpoint)
// to ctx before any OpenAI/Anthropic compatibility middleware rewrites URL paths.
func WithRequestOriginMeta(ctx context.Context, reqID, clientIP, endpoint string) context.Context {
	meta := &requestOriginMeta{
		reqID:    strings.TrimSpace(reqID),
		clientIP: strings.TrimSpace(clientIP),
		endpoint: strings.TrimSpace(endpoint),
	}
	return context.WithValue(ctx, requestOriginMetaKey{}, meta)
}

func requestOriginMetaFromContext(ctx context.Context) *requestOriginMeta {
	if ctx == nil {
		return nil
	}
	if v, ok := ctx.Value(requestOriginMetaKey{}).(*requestOriginMeta); ok {
		return v
	}
	return nil
}

func shouldSkipGinAccessLog(method, path string, status int, isDebug bool) bool {
	if isDebug || status < 200 || status >= 300 {
		return false
	}
	if method != http.MethodGet && method != http.MethodHead {
		return false
	}
	switch path {
	case "/", "/api/queue", "/api/ps", "/api/tags", "/api/version":
		return true
	default:
		return false
	}
}

func newServerGinLogger(out io.Writer) gin.HandlerFunc {
	return gin.LoggerWithConfig(gin.LoggerConfig{
		Output: out,
		Skip: func(c *gin.Context) bool {
			if c == nil || c.Request == nil || c.Request.URL == nil || c.Writer == nil {
				return false
			}
			rawDbg := envconfig.Var("OLLAMA_DEBUG")
			isDebug := envconfig.LogLevel() <= slog.LevelDebug ||
				strings.EqualFold(rawDbg, "debug") ||
				strings.EqualFold(rawDbg, "trace")
			return shouldSkipGinAccessLog(c.Request.Method, c.Request.URL.Path, c.Writer.Status(), isDebug)
		},
	})
}

func requestOriginTagMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		if c.Request == nil {
			c.Next()
			return
		}
		clientIP := strings.TrimSpace(c.Request.RemoteAddr)
		if host, _, err := net.SplitHostPort(clientIP); err == nil && host != "" {
			clientIP = host
		}
		endpoint := c.Request.Method + " " + c.Request.URL.Path
		reqID := fmt.Sprintf("r-%06x", globalIngressReqSeq.Add(1))
		ctx := WithRequestOriginMeta(c.Request.Context(), reqID, clientIP, endpoint)
		origin := requestOriginMetaFromContext(ctx)
		c.Request = c.Request.WithContext(ctx)
		c.Header("X-Ollama-Request-Id", reqID)

		c.Next()

		// Only mark completedHTTP when the request context was NOT canceled mid-stream;
		// streaming endpoints write HTTP 200 headers on the first chunk before a disconnect.
		if origin != nil && c.Request.Context().Err() == nil && c.Writer != nil && c.Writer.Status() > 0 {
			st := c.Writer.Status()
			origin.httpStatus.Store(int32(st))
			if st < 400 {
				origin.completedHTTP.Store(true)
			}
		}
	}
}

func modelDisplayLabel(m *Model) string {
	if m == nil {
		return "unknown"
	}
	if m.ShortName != "" {
		if s := model.ParseName(m.ShortName).DisplayShortest(); s != "" {
			return s
		}
		return m.ShortName
	}
	if m.Name != "" {
		if s := model.ParseName(m.Name).DisplayShortest(); s != "" {
			return s
		}
		return m.Name
	}
	return m.ModelPath
}

func priorityLabel(p int) string {
	switch {
	case p >= RequestPriorityHigh:
		return "high"
	case p <= RequestPriorityLow:
		return "low"
	default:
		return "normal"
	}
}

func formatDeviceIDLabels(devs []ml.DeviceID) []string {
	out := make([]string, 0, len(devs))
	for _, g := range devs {
		switch {
		case g.Library != "" && g.ID != "":
			out = append(out, g.Library+":"+g.ID)
		case g.ID != "":
			out = append(out, g.ID)
		case g.Library != "":
			out = append(out, g.Library)
		}
	}
	return out
}

func formatDeviceInfoLabels(devs []ml.DeviceInfo) []string {
	out := make([]string, 0, len(devs))
	for _, g := range devs {
		if g.Name != "" {
			out = append(out, g.Name)
		} else if g.Library != "" && g.ID != "" {
			out = append(out, g.Library+":"+g.ID)
		} else if g.ID != "" {
			out = append(out, g.ID)
		}
	}
	return out
}

type activeJobEntry struct {
	id              string
	state           string // "loading" or "running"
	model           string
	modelKey        string
	replicaID       int
	gpus            []string
	client          string
	endpoint        string
	priority        int
	promptEstTokens int
	enqueuedAt      time.Time
	startedAt       time.Time
	reason          string
}

func (s *Scheduler) recordJobLoading(req *LlmRequest, loadGpus []ml.DeviceInfo) {
	if req == nil || req.reqID == "" {
		return
	}
	now := time.Now()
	if req.enqueuedAt.IsZero() {
		req.enqueuedAt = now
	}
	entry := &activeJobEntry{
		id:              req.reqID,
		state:           "loading",
		model:           modelDisplayLabel(req.model),
		modelKey:        schedulerModelKey(req.model),
		gpus:            formatDeviceInfoLabels(loadGpus),
		client:          req.clientIP,
		endpoint:        req.endpoint,
		priority:        req.priority,
		promptEstTokens: req.estimatedTokens,
		enqueuedAt:      req.enqueuedAt,
		startedAt:       now,
		reason:          "loading model into VRAM",
	}
	s.jobsMu.Lock()
	if s.activeJobs == nil {
		s.activeJobs = make(map[*LlmRequest]*activeJobEntry)
	}
	s.activeJobs[req] = entry
	s.jobsMu.Unlock()
}

// clearJobLoadingSilent removes a transient loading entry when s.load returns true
// to trigger eviction or automatic context reduction before retrying.
func (s *Scheduler) clearJobLoadingSilent(req *LlmRequest) {
	if req == nil {
		return
	}
	s.jobsMu.Lock()
	delete(s.activeJobs, req)
	s.jobsMu.Unlock()
}

func (s *Scheduler) recordJobStarted(req *LlmRequest, repID int, gpuLabels []string, inFlight, slots int) {
	if req == nil || req.reqID == "" {
		return
	}
	now := time.Now()
	if req.enqueuedAt.IsZero() {
		req.enqueuedAt = now
	}
	req.startedAt = now
	entry := &activeJobEntry{
		id:              req.reqID,
		state:           "running",
		model:           modelDisplayLabel(req.model),
		modelKey:        schedulerModelKey(req.model),
		replicaID:       repID,
		gpus:            slices.Clone(gpuLabels),
		client:          req.clientIP,
		endpoint:        req.endpoint,
		priority:        req.priority,
		promptEstTokens: req.estimatedTokens,
		enqueuedAt:      req.enqueuedAt,
		startedAt:       now,
	}
	s.jobsMu.Lock()
	if s.activeJobs == nil {
		s.activeJobs = make(map[*LlmRequest]*activeJobEntry)
	}
	s.activeJobs[req] = entry
	s.jobsMu.Unlock()

	waitMS := now.Sub(req.enqueuedAt).Milliseconds()
	isEmbed := strings.Contains(req.endpoint, "embed")
	if !isEmbed || waitMS >= 10 {
		slog.Info("job_started",
			"id", req.reqID,
			"model", entry.model,
			"replica", repID,
			"gpus", strings.Join(gpuLabels, ","),
			"client", req.clientIP,
			"endpoint", req.endpoint,
			"priority", priorityLabel(req.priority),
			"queue_wait_ms", waitMS,
			"active_slots", fmt.Sprintf("%d/%d", inFlight, max(slots, 1)),
		)
	}
}

func (s *Scheduler) recordJobFinished(req *LlmRequest) {
	if req == nil {
		return
	}
	s.jobsMu.Lock()
	entry, existed := s.activeJobs[req]
	if existed {
		delete(s.activeJobs, req)
	}
	s.jobsMu.Unlock()
	if !existed {
		return
	}

	now := time.Now()
	waitMS := entry.startedAt.Sub(entry.enqueuedAt).Milliseconds()
	runMS := now.Sub(entry.startedAt).Milliseconds()
	status := "completed"
	if entry.state == "loading" {
		status = "load_aborted"
	} else if req.originMeta != nil && !req.originMeta.completedHTTP.Load() {
		if st := req.originMeta.httpStatus.Load(); st >= 400 && st != 499 {
			status = "http_error"
		} else if req.ctx != nil && req.ctx.Err() != nil {
			status = "client_canceled"
		}
	}
	isEmbed := strings.Contains(entry.endpoint, "embed")
	if !isEmbed || waitMS >= 10 || runMS >= 250 || status != "completed" {
		slog.Info("job_finished",
			"id", entry.id,
			"model", entry.model,
			"replica", entry.replicaID,
			"client", entry.client,
			"endpoint", entry.endpoint,
			"status", status,
			"queue_wait_ms", waitMS,
			"run_ms", runMS,
		)
	}
}

func (s *Scheduler) clearActiveJobs() {
	s.jobsMu.Lock()
	clear(s.activeJobs)
	s.jobsMu.Unlock()
}

// SnapshotQueue builds a consistent point-in-time snapshot of GPU headroom, running/loading jobs,
// and priority-ordered queued requests for GET /api/queue and `ollama queue`.
func (s *Scheduler) SnapshotQueue(ctx context.Context) api.QueueResponse {
	now := time.Now()
	hostCapBytes, _ := s.HostKVCacheBytes()
	s.cfgMu.RLock()
	sharedL2Dir := strings.TrimSpace(s.hostKVCacheDir) != ""
	s.cfgMu.RUnlock()
	resp := api.QueueResponse{
		HostL2CapBytes: hostCapBytes,
		Running:        []api.QueueJob{},
		Queued:         []api.QueueJob{},
	}

	s.loadedMu.Lock()
	allRunners := s.allLoadedRunnersLocked()
	isLoadingAny := s.activeLoading != nil
	s.loadedMu.Unlock()

	type modelSlotSummary struct {
		inFlight   int
		totalSlots int
		loading    bool
		parked     bool
	}
	modelState := make(map[string]modelSlotSummary, len(allRunners))
	mappedByGPU := make(map[ml.DeviceID]uint64)
	parkedByGPU := make(map[ml.DeviceID]uint64)
	reclaimByGPU := make(map[ml.DeviceID]uint64)
	var hostL2Bytes uint64

	teleCtx, teleCancel := context.WithTimeout(ctx, 200*time.Millisecond)
	runnersSnap := make([]ml.FilteredRunnerDiscovery, 0, len(allRunners))
	for _, r := range allRunners {
		if r == nil {
			continue
		}
		r.tryRefreshKVTelemetry(teleCtx)
		r.tryRefreshVRAMTelemetry(teleCtx)
		if !r.refMu.TryLock() {
			if r.unloading.Load() || r.model.Load() == nil {
				continue
			}
			st := modelState[r.modelKey]
			if r.startupLoading.Load() {
				st.loading = true
				st.inFlight++
			}
			st.totalSlots += max(r.numParallel, 1)
			modelState[r.modelKey] = st
			for devID, res := range r.reservedVRAM {
				mappedByGPU[devID] += res
			}
			continue
		}
		if r.unloaded || r.unloading.Load() {
			r.refMu.Unlock()
			continue
		}
		runnersSnap = append(runnersSnap, r)
		st := modelState[r.modelKey]
		st.inFlight += int(r.activeLoadLocked())
		st.totalSlots += max(r.numParallel, 1)
		if r.loading {
			st.loading = true
		}
		if r.weightsParkedBytes > 0 {
			st.parked = true
		}
		modelState[r.modelKey] = st

		if sharedL2Dir {
			if r.kvL2CachedBytes > hostL2Bytes {
				hostL2Bytes = r.kvL2CachedBytes
			}
		} else {
			hostL2Bytes += r.kvL2CachedBytes
		}
		nDevs := uint64(max(len(r.gpus), 1))
		for _, devID := range r.gpus {
			var used uint64
			if r.llama != nil {
				used = r.llama.VRAMByGPU(devID)
			}
			if res := r.reservedVRAM[devID]; res > used {
				used = res
			}
			used = r.effectiveMappedVRAMForGPULocked(devID, used)
			mappedByGPU[devID] += used
			parkedByGPU[devID] += r.weightsParkedBytes / nDevs
			reclaimByGPU[devID] += r.vramReclaimableBytes / nDevs
		}
		r.refMu.Unlock()
	}
	teleCancel()
	resp.HostL2Bytes = hostL2Bytes

	if s.getGpuFn != nil {
		probeCtx, cancel := context.WithTimeout(ctx, 250*time.Millisecond)
		rawGPUs := slices.Clone(s.getGpuFn(probeCtx, runnersSnap))
		cancel()
		s.updateFreeSpace(rawGPUs)
		for _, g := range rawGPUs {
			if strings.EqualFold(g.Library, "cpu") {
				continue
			}
			name := g.Name
			if name == "" {
				name = g.Description
			}
			resp.GPUs = append(resp.GPUs, api.QueueGPUStatus{
				ID:               g.ID,
				Library:          g.Library,
				Name:             name,
				TotalBytes:       g.TotalMemory,
				AvailableBytes:   g.FreeMemory,
				MappedBytes:      mappedByGPU[g.DeviceID],
				ParkedBytes:      parkedByGPU[g.DeviceID],
				ReclaimableBytes: reclaimByGPU[g.DeviceID],
			})
		}
	}

	s.jobsMu.Lock()
	runningEntries := make([]activeJobEntry, 0, len(s.activeJobs))
	for _, e := range s.activeJobs {
		if e != nil {
			cp := *e
			cp.gpus = slices.Clone(e.gpus)
			runningEntries = append(runningEntries, cp)
		}
	}
	s.jobsMu.Unlock()

	slices.SortFunc(runningEntries, func(a, b activeJobEntry) int {
		if c := a.startedAt.Compare(b.startedAt); c != 0 {
			return c
		}
		return cmp.Compare(a.id, b.id)
	})
	runningByModel := make(map[string]int, len(runningEntries))
	for _, e := range runningEntries {
		if e.modelKey != "" {
			if e.state == "loading" {
				st := modelState[e.modelKey]
				st.loading = true
				modelState[e.modelKey] = st
			} else if e.state == "running" {
				runningByModel[e.modelKey]++
			}
		}
		resp.Running = append(resp.Running, api.QueueJob{
			ID:              e.id,
			State:           e.state,
			Model:           e.model,
			ReplicaID:       e.replicaID,
			GPUs:            e.gpus,
			Client:          e.client,
			Endpoint:        e.endpoint,
			Priority:        priorityLabel(e.priority),
			PromptEstTokens: e.promptEstTokens,
			EnqueuedAt:      e.enqueuedAt,
			StartedAt:       e.startedAt,
			QueueWaitMS:     max(int64(0), e.startedAt.Sub(e.enqueuedAt).Milliseconds()),
			RunningMS:       max(int64(0), now.Sub(e.startedAt).Milliseconds()),
			Reason:          e.reason,
		})
	}
	for mKey, cnt := range runningByModel {
		if st, ok := modelState[mKey]; ok && cnt > st.inFlight {
			st.inFlight = cnt
			modelState[mKey] = st
		}
	}

	agingDeadline := s.AgingDeadline()
	orderedWaiters := s.orderedWaitQueueSnapshotNonBlocking()
	pos := 0
	for _, w := range orderedWaiters {
		if w == nil || (w.ctx != nil && w.ctx.Err() != nil) {
			continue
		}
		pos++
		mKey := schedulerModelKey(w.model)
		st, loaded := modelState[mKey]
		var reason string
		switch {
		case st.loading:
			reason = "loading model"
		case loaded && st.parked && st.inFlight == 0:
			reason = "waking parked weights"
		case loaded && st.totalSlots > 0 && st.inFlight >= st.totalSlots:
			reason = fmt.Sprintf("slots full (%d/%d)", st.inFlight, st.totalSlots)
		case loaded:
			reason = "waiting for KV / VRAM headroom"
		case isLoadingAny:
			reason = "waiting behind model load"
		default:
			reason = "waiting for GPU / VRAM"
		}
		waitDur := now.Sub(w.enqueuedAt)
		aged := agingDeadline > 0 && !w.enqueuedAt.IsZero() && waitDur >= agingDeadline
		resp.Queued = append(resp.Queued, api.QueueJob{
			ID:              w.reqID,
			Position:        pos,
			State:           "queued",
			Model:           modelDisplayLabel(w.model),
			Client:          w.clientIP,
			Endpoint:        w.endpoint,
			Priority:        priorityLabel(w.priority),
			Aged:            aged,
			PromptEstTokens: w.estimatedTokens,
			EnqueuedAt:      w.enqueuedAt,
			QueueWaitMS:     max(int64(0), waitDur.Milliseconds()),
			Reason:          reason,
		})
	}

	return resp
}

func (s *Server) QueueHandler(c *gin.Context) {
	if s.sched == nil {
		c.JSON(http.StatusOK, api.QueueResponse{
			Running: []api.QueueJob{},
			Queued:  []api.QueueJob{},
		})
		return
	}
	ctx := context.Background()
	if c.Request != nil {
		ctx = c.Request.Context()
	}
	c.JSON(http.StatusOK, s.sched.SnapshotQueue(ctx))
}

func logScheduleLoadPlan(m *Model, gpus []ml.DeviceInfo, splitMode, tensorSplit, kvType string, nCtx, nSlots, nBatch int, vmm, lazyMMProj bool, bootVRAM uint64) {
	slog.Info("sched_load_plan",
		"model", modelDisplayLabel(m),
		"gpus", strings.Join(formatDeviceInfoLabels(gpus), ","),
		"split_mode", splitMode,
		"tensor_split", tensorSplit,
		"kv_type", kvType,
		"n_ctx", nCtx,
		"n_slots", nSlots,
		"n_batch", nBatch,
		"vmm", vmm,
		"lazy_mmproj", lazyMMProj,
		"boot_vram", format.HumanBytes2(bootVRAM),
	)
}
