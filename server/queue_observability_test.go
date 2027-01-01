package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func TestQueueEndpointAndSchedulerJobLifecycle(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond
	rocm0 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "0", Library: "ROCm"},
		Name:        "ROCm0",
		Description: "AMD Instinct MI100",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  32 * format.GibiByte,
	}
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 128 * format.GibiByte, FreeMemory: 96 * format.GibiByte}
	}
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{rocm0}
	}

	m := createReplicaTestModel(t, "qwen3.8:27b-mtp-q8_0", 4, 32768)
	s.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		devID := assigned[0].DeviceID
		return &mockVirtualLlm{
			mockLlm: mockLlm{
				modelPath:     modelPath,
				totalSize:     28 * format.GibiByte,
				vramSize:      28 * format.GibiByte,
				vramByGPU:     map[ml.DeviceID]uint64{devID: 28 * format.GibiByte},
				contextLength: cfg.KVPoolTokens,
			},
			status: llm.VRAMStatus{
				VMMSupported:        true,
				WeightsVMM:          true,
				WeightsVirtualBytes: 27 * format.GibiByte,
				WeightsMappedBytes:  27 * format.MebiByte * 1024,
				KVVMM:               true,
				KVVirtualBytes:      2 * format.GibiByte,
				KVMappedBytes:       256 * format.MebiByte,
			},
		}, nil
	}
	s.Run(ctx)
	defer s.unloadAllRunners()

	srv := &Server{sched: s}
	keepAlive := &api.Duration{Duration: 2 * time.Minute}

	// Request 1: actively running on Slot 0 from RFC 5737 test IP 192.0.2.10 via OpenAI /v1/chat/completions
	ctx1, done1 := context.WithCancel(
		WithRequestOriginMeta(
			WithRequestSchedulingMeta(ctx, RequestPriorityNormal, "System prompt for worker 1"),
			"r-test01",
			"192.0.2.10",
			"POST /v1/chat/completions",
		),
	)
	opts := api.DefaultOptions()
	opts.NumCtx = 8192
	rCh1, errCh1 := s.getRunner(ctx1, m, opts, keepAlive, false, false, nil)
	select {
	case r1 := <-rCh1:
		require.NotNil(t, r1)
	case err := <-errCh1:
		require.NoError(t, err)
	}

	// Request 2: queued behind Request 1 from 192.0.2.20 via /api/chat with high priority
	ctx2, done2 := context.WithCancel(
		WithRequestOriginMeta(
			WithRequestSchedulingMeta(ctx, RequestPriorityHigh, "Urgent interactive chat prompt"),
			"r-test02",
			"192.0.2.20",
			"POST /api/chat",
		),
	)
	rCh2, errCh2 := s.getRunner(ctx2, m, opts, keepAlive, false, false, nil)

	// Wait until Request 2 is visible in waitQueue via GET /api/queue
	var qResp api.QueueResponse
	require.Eventually(t, func() bool {
		w := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(w)
		c.Request = httptest.NewRequest(http.MethodGet, "/api/queue", nil)
		srv.QueueHandler(c)
		if w.Code != http.StatusOK {
			return false
		}
		if err := json.Unmarshal(w.Body.Bytes(), &qResp); err != nil {
			return false
		}
		return len(qResp.Running) == 1 && len(qResp.Queued) == 1
	}, 2*time.Second, 10*time.Millisecond)

	require.Equal(t, "r-test01", qResp.Running[0].ID)
	require.Equal(t, "running", qResp.Running[0].State)
	require.Equal(t, "qwen3.8:27b-mtp-q8_0", qResp.Running[0].Model)
	require.Equal(t, "192.0.2.10", qResp.Running[0].Client)
	require.Equal(t, "POST /v1/chat/completions", qResp.Running[0].Endpoint)
	require.Equal(t, 1, qResp.Running[0].ReplicaID)
	require.NotEmpty(t, qResp.Running[0].GPUs)

	require.Equal(t, 1, qResp.Queued[0].Position)
	require.Equal(t, "r-test02", qResp.Queued[0].ID)
	require.Equal(t, "queued", qResp.Queued[0].State)
	require.Equal(t, "qwen3.8:27b-mtp-q8_0", qResp.Queued[0].Model)
	require.Equal(t, "192.0.2.20", qResp.Queued[0].Client)
	require.Equal(t, "POST /api/chat", qResp.Queued[0].Endpoint)
	require.Equal(t, "high", qResp.Queued[0].Priority)
	require.Contains(t, qResp.Queued[0].Reason, "slots full")
	require.NotEmpty(t, qResp.GPUs)

	// Finish Request 1 -> Request 2 transitions to Running -> Finish Request 2 -> Queue empty
	done1()
	select {
	case r2 := <-rCh2:
		require.NotNil(t, r2)
	case err := <-errCh2:
		require.NoError(t, err)
	}
	done2()

	require.Eventually(t, func() bool {
		w := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(w)
		c.Request = httptest.NewRequest(http.MethodGet, "/api/queue", nil)
		srv.QueueHandler(c)
		var emptyResp api.QueueResponse
		_ = json.Unmarshal(w.Body.Bytes(), &emptyResp)
		return len(emptyResp.Running) == 0 && len(emptyResp.Queued) == 0
	}, 2*time.Second, 10*time.Millisecond)

	// Verify re-parked enqueueWaiter (wasQueued=true) delivers ctx.Err() to errCh when context cancels mid-pop.
	preCanceledCtx, preCancel := context.WithCancel(ctx)
	preCancel()
	preReq := &LlmRequest{
		ctx:       preCanceledCtx,
		model:     m,
		wasQueued: true,
		errCh:     make(chan error, 1),
	}
	s.enqueueWaiter(preReq)
	select {
	case gotErr := <-preReq.errCh:
		require.ErrorIs(t, gotErr, context.Canceled)
	default:
		t.Fatal("enqueueWaiter must deliver ctx.Err() for re-parked queued waiter when context canceled")
	}

	// Verify |idem: suffix stripping on fallback clientID and non-colliding activeJobs when
	// two LlmRequests share the same HTTP request origin context (e.g. compaction retries).
	t.Setenv("OLLAMA_NUM_PARALLEL", "2")
	sharedOrigin := WithRequestOriginMeta(ctx, "r-shared", "192.0.2.55", "POST /v1/responses")
	subA, doneSubA := context.WithCancel(sharedOrigin)
	subB, doneSubB := context.WithCancel(sharedOrigin)
	mDual := createReplicaTestModel(t, "dual-slot:latest", 2, 16384)
	chSubA, errSubA := s.getRunner(subA, mDual, opts, keepAlive, false, false, nil)
	select {
	case <-chSubA:
	case e := <-errSubA:
		require.NoError(t, e)
	}
	chSubB, errSubB := s.getRunner(subB, mDual, opts, keepAlive, false, false, nil)
	select {
	case <-chSubB:
	case e := <-errSubB:
		require.NoError(t, e)
	}
	snapDual := s.SnapshotQueue(ctx)
	require.Len(t, snapDual.Running, 2, "distinct LlmRequests sharing an HTTP context must not collide in activeJobs")
	doneSubA()
	doneSubB()
	require.Eventually(t, func() bool {
		return len(s.SnapshotQueue(ctx).Running) == 0
	}, 2*time.Second, 10*time.Millisecond)
}

func TestSnapshotQueueNonBlockingDuringSlowStartupAndUnload(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	dev0 := ml.DeviceID{Library: "ROCm", ID: "0"}
	s := InitScheduler(ctx)
	s.getGpuFn = func(_ context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		for _, r := range runners {
			_ = r.GetActiveDeviceIDs()
		}
		return []ml.DeviceInfo{{
			DeviceID:    dev0,
			Name:        "ROCm0",
			TotalMemory: 32 * format.GibiByte,
			FreeMemory:  16 * format.GibiByte,
		}}
	}

	mLoading := createReplicaTestModel(t, "slow-startup:latest", 2, 16384)
	rLoading := &runnerRef{
		sched:        s,
		modelKey:     schedulerModelKey(mLoading),
		gpus:         []ml.DeviceID{dev0},
		loading:      true,
		numParallel:  4,
		reservedVRAM: map[ml.DeviceID]uint64{dev0: 4 * format.GibiByte},
	}
	rLoading.model.Store(mLoading)
	rLoading.startupLoading.Store(true)

	mUnloading := createReplicaTestModel(t, "slow-unload:latest", 2, 16384)
	rUnloading := &runnerRef{
		sched:        s,
		modelKey:     schedulerModelKey(mUnloading),
		gpus:         []ml.DeviceID{dev0},
		numParallel:  4,
		reservedVRAM: map[ml.DeviceID]uint64{dev0: 8 * format.GibiByte},
	}
	rUnloading.model.Store(mUnloading)

	s.loadedMu.Lock()
	s.addLoadedRunnerLocked(rLoading)
	s.addLoadedRunnerLocked(rUnloading)
	s.loadedMu.Unlock()

	// Enqueue two waiters so orderedWaitQueueSnapshot also runs its multi-waiter hotResident scan.
	w1 := &LlmRequest{
		ctx:        ctx,
		reqID:      "r-wait01",
		model:      mLoading,
		enqueuedAt: time.Now().Add(-500 * time.Millisecond),
		errCh:      make(chan error, 1),
	}
	w2 := &LlmRequest{
		ctx:        ctx,
		reqID:      "r-wait02",
		model:      mUnloading,
		enqueuedAt: time.Now().Add(-250 * time.Millisecond),
		errCh:      make(chan error, 1),
	}
	s.enqueueWaiter(w1)
	s.enqueueWaiter(w2)

	// Hold rLoading.refMu across a 1.5s simulated WaitUntilRunning, and concurrently hold
	// rUnloading.refMu across unload() (setting model=nil and gpus=nil while holding refMu).
	rLoading.refMu.Lock()
	rUnloading.refMu.Lock()

	releaseLocks := make(chan struct{})
	doneMutating := make(chan struct{})
	go func() {
		defer close(doneMutating)
		rUnloading.unload()
		<-releaseLocks
		rUnloading.refMu.Unlock()
		rLoading.refMu.Unlock()
	}()

	// Give the goroutine a brief moment to execute rUnloading.unload() while still holding refMu.
	require.Eventually(t, func() bool {
		return rUnloading.model.Load() == nil
	}, time.Second, 5*time.Millisecond)

	start := time.Now()
	snap := s.SnapshotQueue(ctx)
	elapsed := time.Since(start)
	close(releaseLocks)
	<-doneMutating

	require.Less(t, elapsed, 250*time.Millisecond, "SnapshotQueue must remain non-blocking while runners hold refMu during startup or unload")
	require.Len(t, snap.GPUs, 1)
	require.Equal(t, uint64(4*format.GibiByte), snap.GPUs[0].MappedBytes, "only loading runner reservedVRAM should be counted; unloading runner must contribute 0")
	require.Len(t, snap.Queued, 2)
}

func TestGinQuietStatusPollingLogger(t *testing.T) {
	gin.SetMode(gin.TestMode)

	var logBuf strings.Builder
	r := gin.New()
	r.Use(newServerGinLogger(&logBuf))
	r.HEAD("/", func(c *gin.Context) { c.Status(http.StatusOK) })
	r.GET("/", func(c *gin.Context) { c.String(http.StatusOK, "Ollama is running") })
	r.GET("/api/queue", func(c *gin.Context) {
		if c.Query("fail") == "1" {
			c.String(http.StatusInternalServerError, "err")
			return
		}
		c.JSON(http.StatusOK, gin.H{"ok": true})
	})
	r.GET("/api/ps", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"models": []any{}}) })
	r.GET("/api/tags", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"models": []any{}}) })
	r.GET("/api/version", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"version": "0.40.28"}) })
	r.POST("/v1/chat/completions", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"ok": true}) })

	t.Setenv("OLLAMA_DEBUG", "INFO")
	for _, tc := range []struct {
		method string
		target string
	}{
		{http.MethodHead, "/"},
		{http.MethodGet, "/"},
		{http.MethodGet, "/api/queue"},
		{http.MethodGet, "/api/ps"},
		{http.MethodGet, "/api/tags"},
		{http.MethodGet, "/api/version"},
	} {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(tc.method, tc.target, nil)
		r.ServeHTTP(w, req)
		require.Equal(t, http.StatusOK, w.Code)
	}
	require.Empty(t, logBuf.String(), "200 OK status/health polls must be suppressed from Gin access logs at INFO")

	// Non-200 on a status endpoint MUST still be logged.
	wErr := httptest.NewRecorder()
	r.ServeHTTP(wErr, httptest.NewRequest(http.MethodGet, "/api/queue?fail=1", nil))
	require.Equal(t, http.StatusInternalServerError, wErr.Code)
	require.Contains(t, logBuf.String(), "/api/queue")

	// Normal inference POST returning 200 MUST still be logged.
	logBuf.Reset()
	wChat := httptest.NewRecorder()
	r.ServeHTTP(wChat, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil))
	require.Equal(t, http.StatusOK, wChat.Code)
	require.Contains(t, logBuf.String(), "/v1/chat/completions")

	// When OLLAMA_DEBUG=1 (or DEBUG), even 200 OK /api/queue polls are logged.
	logBuf.Reset()
	t.Setenv("OLLAMA_DEBUG", "1")
	wDbg := httptest.NewRecorder()
	r.ServeHTTP(wDbg, httptest.NewRequest(http.MethodGet, "/api/queue", nil))
	require.Equal(t, http.StatusOK, wDbg.Code)
	require.Contains(t, logBuf.String(), "/api/queue")

	// Authoritative VMM paged KV telemetry with 0 physically affordable free tokens
	// must NOT fall back to (virtual_total - used) = 224144.
	rVMM := &runnerRef{numParallel: 4}
	rVMM.applyKVPagedStatsLocked(llm.KVPagedStats{
		Paged:       true,
		PageSize:    16,
		TotalTokens: 262144,
		UsedTokens:  38000,
		FreeTokens:  0,
	})
	require.Equal(t, 0, rVMM.freeKVTokensLocked())
	require.Equal(t, 0, rVMM.admissibleFreeKVTokensLocked())
	require.Equal(t, 38000, rVMM.kvUsedTokens)
}
