package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

func createReplicaTestModel(t *testing.T, name string, blocks uint32, trainCtx uint32) *Model {
	t.Helper()
	p, _ := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.context_length":          trainCtx,
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             blocks,
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "blk.0.attn.weight", Type: gguf.TensorTypeF32, Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Type: gguf.TensorTypeF32, Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})
	return &Model{
		Name:      name,
		ShortName: name,
		ModelPath: p,
		Config:    model.ConfigV2{Capabilities: []string{"completion"}},
	}
}

func mockMultiGPUs(count int, totalEach uint64) []ml.DeviceInfo {
	gpus := make([]ml.DeviceInfo, count)
	for i := range count {
		id := string(rune('0' + i))
		gpus[i] = ml.DeviceInfo{
			DeviceID:    ml.DeviceID{ID: id, Library: "ROCm"},
			Name:        "ROCm" + id,
			Description: "AMD Instinct MI100",
			TotalMemory: totalEach,
			FreeMemory:  totalEach,
		}
	}
	return gpus
}

func TestSchedElasticMultiGPUReplicaScaleOut(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond

	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 256 * format.GibiByte, FreeMemory: 256 * format.GibiByte}
	}
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return mockMultiGPUs(4, 32*format.GibiByte)
	}

	// 16 blocks @ 32768 ctx = ~8 GiB per replica (fits easily on 1x 32 GiB GPU, 4 GPUs available)
	m := createReplicaTestModel(t, "replica-scale-model", 16, 32768)

	var spawnMu sync.Mutex
	var spawnedGPUs []ml.DeviceID
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		require.Len(t, gpus, 1, "single-GPU replica should bind to 1 GPU")
		devID := gpus[0].DeviceID
		spawnMu.Lock()
		spawnedGPUs = append(spawnedGPUs, devID)
		spawnMu.Unlock()
		return &mockLlm{
			modelPath: modelPath,
			totalSize: 18 * format.GibiByte,
			vramSize:  18 * format.GibiByte,
			vramByGPU: map[ml.DeviceID]uint64{devID: 18 * format.GibiByte},
		}, nil
	}

	s.Run(ctx)

	const numConcurrent = 4
	reqCancels := make([]context.CancelFunc, numConcurrent)
	runnersGot := make([]*runnerRef, numConcurrent)

	var wg sync.WaitGroup
	for i := range numConcurrent {
		reqCtx, reqCancel := context.WithCancel(ctx)
		reqCancels[i] = reqCancel
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			opts := api.DefaultOptions()
			opts.NumCtx = 32768
			keepAlive := &api.Duration{Duration: 50 * time.Millisecond}
			runCh, errCh := s.getRunner(reqCtx, m, opts, keepAlive, false, false, nil)
			select {
			case r := <-runCh:
				runnersGot[idx] = r
			case err := <-errCh:
				t.Errorf("request %d failed: %v", idx, err)
			case <-ctx.Done():
				t.Errorf("request %d timed out", idx)
			}
		}(i)
	}
	wg.Wait()

	// All 4 concurrent requests must have received 4 distinct replicas across 4 distinct GPUs!
	distinctRunners := map[*runnerRef]bool{}
	distinctGPUs := map[ml.DeviceID]bool{}
	for i, r := range runnersGot {
		require.NotNil(t, r, "runner %d nil", i)
		distinctRunners[r] = true
		require.Len(t, r.gpus, 1)
		distinctGPUs[r.gpus[0]] = true
	}
	require.Len(t, distinctRunners, 4, "expected 4 distinct replicas for 4 concurrent requests on 4 GPUs")
	require.Len(t, distinctGPUs, 4, "expected each replica placed on a distinct GPU without oversubscription")

	// Release all 4 requests and verify idle expiry cleans up all 4 replicas
	for _, c := range reqCancels {
		c()
	}
	require.Eventually(t, func() bool {
		return s.LoadedReplicaCount(schedulerModelKey(m)) == 0
	}, 2*time.Second, 10*time.Millisecond)
}

func TestSchedCacheLocalityAndLoadAwareBatching(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "2")
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 128 * format.GibiByte, FreeMemory: 128 * format.GibiByte}
	}
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return mockMultiGPUs(2, 32*format.GibiByte)
	}

	m := createReplicaTestModel(t, "prefix-sticky-model", 8, 16384)
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		devID := gpus[0].DeviceID
		return &mockLlm{
			modelPath:     modelPath,
			contextLength: opts.NumCtx,
			totalSize:     10 * format.GibiByte,
			vramSize:      10 * format.GibiByte,
			vramByGPU:     map[ml.DeviceID]uint64{devID: 10 * format.GibiByte},
		}, nil
	}

	s.Run(ctx)
	opts := api.DefaultOptions()
	opts.NumCtx = 8192
	keepAlive := &api.Duration{Duration: time.Minute}

	alphaPrefix := strings.Repeat("SYSTEM TENANT ALPHA WORKSPACE RULES AND SCHEMA DEFINITIONS. ", 8)
	betaPrefix := strings.Repeat("SYSTEM TENANT BETA FINANCIAL PIPELINE INSTRUCTIONS AND TOOLS. ", 8)

	// Spawn 2 replicas concurrently on GPU0 and GPU1 with distinct prefixes
	ctxA, doneA := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, alphaPrefix+"Question 1"))
	ctxB, doneB := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, betaPrefix+"Question 1"))

	chA, errA := s.getRunner(ctxA, m, opts, keepAlive, false, false, nil)
	var repAlpha, repBeta *runnerRef
	select {
	case repAlpha = <-chA:
	case err := <-errA:
		require.NoError(t, err)
	}

	chB, errB := s.getRunner(ctxB, m, opts, keepAlive, false, false, nil)
	select {
	case repBeta = <-chB:
	case err := <-errB:
		require.NoError(t, err)
	}
	require.NotSame(t, repAlpha, repBeta, "expected 2 distinct replicas across the 2 GPUs")

	// Step 4 check while BOTH replicas are busy (refCount == 1, numParallel == 2):
	// A new request sharing betaPrefix MUST batch onto repBeta!
	ctxB2, doneB2 := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, betaPrefix+"Follow-up while busy"))
	chB2, errB2 := s.getRunner(ctxB2, m, opts, keepAlive, false, false, nil)
	select {
	case got := <-chB2:
		require.Same(t, repBeta, got, "Step 4: busy batching must pick replica with longest matching prefix")
	case err := <-errB2:
		require.NoError(t, err)
	}
	doneB2()

	// Release initial requests so both replicas become idle while retaining their cached prefix hashes
	doneA()
	doneB()
	require.Eventually(t, func() bool {
		repAlpha.refMu.Lock()
		idleA := repAlpha.isIdleLocked()
		repAlpha.refMu.Unlock()
		repBeta.refMu.Lock()
		idleB := repBeta.isIdleLocked()
		repBeta.refMu.Unlock()
		return idleA && idleB
	}, time.Second, 5*time.Millisecond)

	// Step 1 check while BOTH replicas are idle:
	// Request with betaPrefix -> repBeta; request with alphaPrefix -> repAlpha!
	ctxBetaIdle, doneBetaIdle := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, betaPrefix+"Turn 2"))
	defer doneBetaIdle()
	chBetaIdle, _ := s.getRunner(ctxBetaIdle, m, opts, keepAlive, false, false, nil)
	require.Same(t, repBeta, <-chBetaIdle, "Step 1: must pick idle replica holding longest matching prefix")

	// Step 2 check: repBeta is now busy, repAlpha is idle -> unrelated prompt picks idle repAlpha
	ctxUnrelated, doneUnrelated := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, "Completely new unrelated prompt"))
	defer doneUnrelated()
	chUnrelated, _ := s.getRunner(ctxUnrelated, m, opts, keepAlive, false, false, nil)
	require.Same(t, repAlpha, <-chUnrelated, "Step 2: must pick remaining idle replica")
}

func TestSchedPriorityQueuePreemptionAndCancellation(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 64 * format.GibiByte}
	}
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return mockMultiGPUs(1, 32*format.GibiByte)
	}

	m := createReplicaTestModel(t, "priority-model", 8, 8192)
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		devID := gpus[0].DeviceID
		return &mockLlm{
			modelPath:     modelPath,
			contextLength: opts.NumCtx,
			totalSize:     12 * format.GibiByte,
			vramSize:      12 * format.GibiByte,
			vramByGPU:     map[ml.DeviceID]uint64{devID: 12 * format.GibiByte},
		}, nil
	}

	s.Run(ctx)
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	keepAlive := &api.Duration{Duration: time.Minute}

	// 1. Occupy the sole 1-slot replica with holder request
	holderCtx, holderDone := context.WithCancel(ctx)
	holderCh, holderErr := s.getRunner(holderCtx, m, opts, keepAlive, false, false, nil)
	select {
	case r := <-holderCh:
		require.NotNil(t, r)
	case err := <-holderErr:
		require.NoError(t, err)
	}

	// 2. While replica is 100% full, enqueue: LOW, NORMAL, HIGH-TO-CANCEL, HIGH
	lowCtx, lowDone := context.WithCancel(WithRequestSchedulingMeta(ctx, ParseRequestPriority("low"), "low prompt"))
	defer lowDone()
	lowCh, _ := s.getRunner(lowCtx, m, opts, keepAlive, false, false, nil)

	time.Sleep(10 * time.Millisecond)
	normCtx, normDone := context.WithCancel(WithRequestSchedulingMeta(ctx, ParseRequestPriority("normal"), "normal prompt"))
	defer normDone()
	normCh, _ := s.getRunner(normCtx, m, opts, keepAlive, false, false, nil)

	time.Sleep(10 * time.Millisecond)
	cancelHighCtx, cancelHighNow := context.WithCancel(WithRequestSchedulingMeta(ctx, ParseRequestPriority("high"), "cancelled high"))
	_, cancelHighErrCh := s.getRunner(cancelHighCtx, m, opts, keepAlive, false, false, nil)

	time.Sleep(10 * time.Millisecond)
	highCtx, highDone := context.WithCancel(WithRequestSchedulingMeta(ctx, ParseRequestPriority("high"), "active high"))
	defer highDone()
	highCh, _ := s.getRunner(highCtx, m, opts, keepAlive, false, false, nil)

	// Wait until all 4 are parked in the priority queue
	require.Eventually(t, func() bool {
		return s.QueuedRequestCount() == 4
	}, time.Second, 5*time.Millisecond)

	// 3. Cancel cancelHighCtx while still parked — must return context.Canceled immediately!
	cancelHighNow()
	select {
	case err := <-cancelHighErrCh:
		require.ErrorIs(t, err, context.Canceled)
	case <-time.After(500 * time.Millisecond):
		t.Fatal("cancelled queued request did not fail promptly")
	}
	require.Eventually(t, func() bool {
		return s.QueuedRequestCount() == 3
	}, time.Second, 5*time.Millisecond)

	// 4. Release holder -> HIGH must dispatch first, then NORMAL, then LOW!
	var order []string
	holderDone()

	select {
	case <-highCh:
		order = append(order, "high")
	case <-normCh:
		t.Fatal("normal dispatched ahead of high")
	case <-lowCh:
		t.Fatal("low dispatched ahead of high")
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for high priority request")
	}
	highDone()

	select {
	case <-normCh:
		order = append(order, "normal")
	case <-lowCh:
		t.Fatal("low dispatched ahead of normal")
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for normal priority request")
	}
	normDone()

	select {
	case <-lowCh:
		order = append(order, "low")
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for low priority request")
	}
	lowDone()

	require.Equal(t, []string{"high", "normal", "low"}, order)
}

func TestSchedGiantModelMultiGPUEviction(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 256 * format.GibiByte, FreeMemory: 256 * format.GibiByte}
	}
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return mockMultiGPUs(4, 32*format.GibiByte)
	}

	smallModel := createReplicaTestModel(t, "small-replica", 16, 32768) // ~8 GiB
	// 64 blocks @ 65536 ctx = 64 GiB KV -> requires >2 GPUs (cannot fit on 1 GPU, needs multi-GPU pool!)
	giantModel := createReplicaTestModel(t, "giant-multi-gpu", 64, 65536)

	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		vramMap := make(map[ml.DeviceID]uint64, len(gpus))
		if modelPath == smallModel.ModelPath {
			vramMap[gpus[0].DeviceID] = 24 * format.GibiByte
			return &mockLlm{modelPath: modelPath, totalSize: 24 * format.GibiByte, vramSize: 24 * format.GibiByte, vramByGPU: vramMap}, nil
		}
		// Giant model spans multiple GPUs
		require.GreaterOrEqual(t, len(gpus), 3, "giant 64 GiB model must pool multiple GPUs")
		perGPU := (72 * format.GibiByte) / uint64(len(gpus))
		for _, g := range gpus {
			vramMap[g.DeviceID] = perGPU
		}
		return &mockLlm{modelPath: modelPath, totalSize: 72 * format.GibiByte, vramSize: 72 * format.GibiByte, vramByGPU: vramMap}, nil
	}

	s.Run(ctx)
	keepAlive := &api.Duration{Duration: 5 * time.Minute}

	// Populate 3 GPUs with 3 replicas of smallModel (24 GiB each -> leaves only 8+8+8+32 = 56 GiB free across 4 GPUs, < 64 GiB needed!)
	var smallCancels []context.CancelFunc
	for range 3 {
		rc, rcancel := context.WithCancel(ctx)
		smallCancels = append(smallCancels, rcancel)
		opts := api.DefaultOptions()
		opts.NumCtx = 32768
		ch, errCh := s.getRunner(rc, smallModel, opts, keepAlive, false, false, nil)
		select {
		case sr := <-ch:
			require.Equal(t, "single", sr.splitMode)
		case err := <-errCh:
			require.NoError(t, err)
		}
	}
	require.Equal(t, 3, s.LoadedReplicaCount(schedulerModelKey(smallModel)))

	// Mark all 3 small replicas idle
	for _, c := range smallCancels {
		c()
	}
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		defer s.loadedMu.Unlock()
		for _, r := range s.allLoadedRunnersLocked() {
			r.refMu.Lock()
			idle := r.isIdleLocked()
			r.refMu.Unlock()
			if !idle {
				return false
			}
		}
		return true
	}, time.Second, 5*time.Millisecond)

	// Request giantModel (64+ GiB) -> scheduler must evict idle small replicas across GPUs and pool GPUs!
	giantCtx, giantDone := context.WithCancel(ctx)
	defer giantDone()
	giantOpts := api.DefaultOptions()
	giantOpts.NumCtx = 65536
	gCh, gErr := s.getRunner(giantCtx, giantModel, giantOpts, keepAlive, false, false, nil)
	select {
	case gr := <-gCh:
		require.NotNil(t, gr)
		require.GreaterOrEqual(t, len(gr.gpus), 3)
		require.Equal(t, "tp", gr.splitMode)
	case err := <-gErr:
		require.NoError(t, err)
	}
}

func TestAdminConfigHotReloadAndLocalhostGuard(t *testing.T) {
	gin.SetMode(gin.TestMode)
	home := t.TempDir()
	t.Setenv("HOME", home)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	srv := &Server{sched: InitScheduler(ctx)}

	router := gin.New()
	router.GET("/api/admin/config", srv.GetAdminConfigHandler)
	router.POST("/api/admin/config", srv.UpdateAdminConfigHandler)

	// 1. Remote non-loopback client MUST be rejected with 403 Forbidden
	remoteReq := httptest.NewRequest(http.MethodPost, "/api/admin/config", strings.NewReader(`{"gpu_only":true}`))
	remoteReq.RemoteAddr = "192.168.1.50:44321"
	remoteReq.Header.Set("Content-Type", "application/json")
	wRemote := httptest.NewRecorder()
	router.ServeHTTP(wRemote, remoteReq)
	require.Equal(t, http.StatusForbidden, wRemote.Code)

	// 2. Localhost client can live-update gpu_only, max_replicas_per_model, kv_vram_budget, split_mode
	localBody := `{"gpu_only":true,"max_replicas_per_model":3,"kv_vram_budget":"12GiB","split_mode":"tp"}`
	localReq := httptest.NewRequest(http.MethodPost, "/api/admin/config", strings.NewReader(localBody))
	localReq.RemoteAddr = "127.0.0.1:51234"
	localReq.Header.Set("Content-Type", "application/json")
	wLocal := httptest.NewRecorder()
	router.ServeHTTP(wLocal, localReq)
	require.Equal(t, http.StatusOK, wLocal.Code)

	var cfgResp RuntimeAdminConfig
	require.NoError(t, json.Unmarshal(wLocal.Body.Bytes(), &cfgResp))
	require.NotNil(t, cfgResp.GPUOnly)
	require.True(t, *cfgResp.GPUOnly)
	require.NotNil(t, cfgResp.MaxReplicasPerModel)
	require.Equal(t, 3, *cfgResp.MaxReplicasPerModel)
	require.NotNil(t, cfgResp.KVVRAMBudget)
	require.Equal(t, "12GiB", *cfgResp.KVVRAMBudget)
	require.NotNil(t, cfgResp.SplitMode)
	require.Equal(t, "tp", *cfgResp.SplitMode)

	require.True(t, srv.sched.gpuOnlyEnabled())
	require.Equal(t, 3, srv.sched.effectiveMaxReplicas(8))
	require.Equal(t, "12GiB", srv.sched.KVVRAMBudget())
	require.Equal(t, "tp", srv.sched.SplitMode())

	// 3. Invalid split_mode returns 400 Bad Request without corrupting live config
	badReq := httptest.NewRequest(http.MethodPost, "/api/admin/config", strings.NewReader(`{"split_mode":"bogus"}`))
	badReq.RemoteAddr = "[::1]:51235"
	badReq.Header.Set("Content-Type", "application/json")
	wBad := httptest.NewRecorder()
	router.ServeHTTP(wBad, badReq)
	require.Equal(t, http.StatusBadRequest, wBad.Code)
	require.Equal(t, "tp", srv.sched.SplitMode())

	// 4. SIGHUP reload handler reads updated ~/.ollama/server.json without restarting
	cfgDir := filepath.Join(home, ".ollama")
	require.NoError(t, os.MkdirAll(cfgDir, 0o755))
	require.NoError(t, os.WriteFile(
		filepath.Join(cfgDir, "server.json"),
		[]byte(`{"gpu_only":false,"max_replicas_per_model":2,"kv_vram_budget":"8GiB","split_mode":"layer"}`),
		0o644,
	))
	srv.ReloadRuntimeConfig()
	require.False(t, srv.sched.gpuOnlyEnabled())
	require.Equal(t, 2, srv.sched.effectiveMaxReplicas(8))
	require.Equal(t, "8GiB", srv.sched.KVVRAMBudget())
	require.Equal(t, "layer", srv.sched.SplitMode())
}

func TestPsHandlerMultiReplicaObservability(t *testing.T) {
	gin.SetMode(gin.TestMode)

	m := &Model{
		Name:           "qwen3.8:latest",
		ShortName:      "qwen3.8:latest",
		Digest:         strings.Repeat("c", 64),
		ManifestDigest: strings.Repeat("c", 64),
		Runner:         "llamacpp",
		Config: model.ConfigV2{
			ModelFormat:  "gguf",
			ModelFamily:  "qwen35",
			Capabilities: []string{"completion"},
		},
	}
	opts := api.DefaultOptions()
	opts.NumCtx = 16384

	r1 := &runnerRef{
		replicaID:       1,
		runner:          "llamacpp",
		gpus:            []ml.DeviceID{{ID: "0", Library: "ROCm"}},
		totalSize:       18 * format.GibiByte,
		vramSize:        18 * format.GibiByte,
		refCount:        2,
		numParallel:     4,
		kvTotalTokens:   65536,
		kvUsedTokens:    16384,
		kvLiveTelemetry: true,
		splitMode:       "none",
		expiresAt:       time.Now().Add(10 * time.Minute),
		Options:         &opts,
	}
	r1.model.Store(m)

	r2 := &runnerRef{
		replicaID:       2,
		runner:          "llamacpp",
		gpus:            []ml.DeviceID{{ID: "1", Library: "ROCm"}},
		totalSize:       18 * format.GibiByte,
		vramSize:        18 * format.GibiByte,
		refCount:        1,
		numParallel:     4,
		kvTotalTokens:   65536,
		kvUsedTokens:    32768,
		kvLiveTelemetry: true,
		splitMode:       "none",
		expiresAt:       time.Now().Add(9 * time.Minute),
		Options:         &opts,
	}
	r2.model.Store(m)

	srv := &Server{
		sched: &Scheduler{
			loaded: map[string][]*runnerRef{
				"qwen3.8": {r1, r2},
			},
		},
	}

	router := gin.New()
	router.GET("/api/ps", srv.PsHandler)

	w := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	router.ServeHTTP(w, req)
	require.Equal(t, http.StatusOK, w.Code)

	var resp api.ProcessResponse
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &resp))
	require.Len(t, resp.Models, 2, "/api/ps must report every loaded replica")

	require.Equal(t, 1, resp.Models[0].ReplicaID)
	require.Equal(t, []string{"ROCm:0"}, resp.Models[0].GPUs)
	require.Equal(t, 2, resp.Models[0].InFlight)
	require.Equal(t, 65536, resp.Models[0].KVTotalTokens)
	require.Equal(t, 16384, resp.Models[0].KVUsedTokens)
	require.Equal(t, 49152, resp.Models[0].KVFreeTokens)
	require.InDelta(t, 0.25, resp.Models[0].KVUtilization, 1e-6)

	require.Equal(t, 2, resp.Models[1].ReplicaID)
	require.Equal(t, []string{"ROCm:1"}, resp.Models[1].GPUs)
	require.Equal(t, 1, resp.Models[1].InFlight)
	require.InDelta(t, 0.50, resp.Models[1].KVUtilization, 1e-6)
}
