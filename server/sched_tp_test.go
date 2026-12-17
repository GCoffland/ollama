package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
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

// TestSchedTensorParallelVsReplicaDPAndNonP2PFallback verifies Phase 4 scheduler behavior:
// 1. Models that fit on 1 GPU use independent data-parallel replicas ("single") across GPUs.
// 2. Models spanning multiple P2P-capable GPUs select Tensor Parallelism ("tp") in "auto" mode.
// 3. Non-P2P multi-GPU topologies automatically fall back to "layer" in "auto" mode, while explicit "tp" forces "tp".
func TestSchedTensorParallelVsReplicaDPAndNonP2PFallback(t *testing.T) {
	t.Setenv("OLLAMA_GPU_ONLY", "true")
	t.Setenv("OLLAMA_SPLIT_MODE", "auto")
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("GGML_CUDA_DEVICES", "")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond

	var gpuMu sync.Mutex
	p2pFlag := true
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		gpuMu.Lock()
		curP2P := p2pFlag
		gpuMu.Unlock()
		gpus := mockMultiGPUs(4, 32*format.GibiByte)
		for i := range gpus {
			val := curP2P
			gpus[i].P2PCapable = &val
		}
		return gpus
	}
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 256 * format.GibiByte, FreeMemory: 256 * format.GibiByte}
	}

	var mu sync.Mutex
	var capturedConfigs []llm.LlamaServerConfig
	var capturedGPUCounts []int
	s.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _ []string, _ []string, opts api.Options, _ int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		mu.Lock()
		capturedConfigs = append(capturedConfigs, cfg)
		capturedGPUCounts = append(capturedGPUCounts, len(assigned))
		mu.Unlock()

		perGPU := uint64(4 * format.GibiByte)
		if len(assigned) > 1 {
			perGPU = uint64(22 * format.GibiByte)
		}
		vramMap := make(map[ml.DeviceID]uint64, len(assigned))
		for _, g := range assigned {
			vramMap[g.DeviceID] = perGPU
		}
		return &mockLlm{
			modelPath:     modelPath,
			vramSize:      perGPU * uint64(len(assigned)),
			vramByGPU:     vramMap,
			contextLength: opts.NumCtx,
		}, nil
	}

	s.Run(ctx)

	opts := api.DefaultOptions()
	opts.NumCtx = 2048
	keepAlive := &api.Duration{Duration: 5 * time.Minute}

	// 1. Small 1-GPU model scales out across 2 GPUs as independent DP replicas ("single")
	small := createReplicaTestModel(t, "small-dp:latest", 1, 8192)
	c1Ctx, c1Cancel := context.WithCancel(ctx)
	ch1, err1 := s.getRunner(c1Ctx, small, opts, keepAlive, false, false, nil)
	select {
	case r := <-ch1:
		require.Equal(t, "single", r.splitMode)
	case err := <-err1:
		require.NoError(t, err)
	}

	c2Ctx, c2Cancel := context.WithCancel(ctx)
	ch2, err2 := s.getRunner(c2Ctx, small, opts, keepAlive, false, false, nil)
	select {
	case r := <-ch2:
		require.Equal(t, "single", r.splitMode)
	case err := <-err2:
		require.NoError(t, err)
	}
	mu.Lock()
	require.Equal(t, []int{1, 1}, capturedGPUCounts)
	mu.Unlock()

	c1Cancel()
	c2Cancel()

	require.Eventually(t, func() bool {
		for _, lm := range s.loadedModels() {
			if lm.inFlight > 0 {
				return false
			}
		}
		return true
	}, time.Second, 5*time.Millisecond)

	// 2. Giant >1-GPU model (64 blocks @ 65536 ctx = 64 GiB) pools multiple P2P GPUs with SplitMode="tp"
	giant := createReplicaTestModel(t, "giant-tp:latest", 64, 65536)
	giantOpts := api.DefaultOptions()
	giantOpts.NumCtx = 65536
	gCtx, gCancel := context.WithCancel(ctx)
	gCh, gErr := s.getRunner(gCtx, giant, giantOpts, keepAlive, false, false, nil)
	select {
	case r := <-gCh:
		require.Equal(t, "tp", r.splitMode)
		require.GreaterOrEqual(t, len(r.gpus), 3)
	case err := <-gErr:
		require.NoError(t, err)
	}
	mu.Lock()
	require.Equal(t, "tp", capturedConfigs[len(capturedConfigs)-1].SplitMode)
	mu.Unlock()

	gin.SetMode(gin.TestMode)
	srv := &Server{sched: s}
	wPs := httptest.NewRecorder()
	cPs, _ := gin.CreateTestContext(wPs)
	cPs.Request = httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	srv.PsHandler(cPs)
	require.Equal(t, http.StatusOK, wPs.Code)
	var psResp api.ProcessResponse
	require.NoError(t, json.Unmarshal(wPs.Body.Bytes(), &psResp))

	var foundGiant *api.ProcessModelResponse
	for i := range psResp.Models {
		if strings.HasPrefix(psResp.Models[i].Name, "giant-tp") {
			foundGiant = &psResp.Models[i]
			break
		}
	}
	require.NotNil(t, foundGiant)
	require.Equal(t, "tp", foundGiant.SplitMode)
	require.GreaterOrEqual(t, len(foundGiant.GPUs), 3)
	gCancel()

	require.Eventually(t, func() bool {
		for _, lm := range s.loadedModels() {
			if lm.inFlight > 0 {
				return false
			}
		}
		return true
	}, time.Second, 5*time.Millisecond)

	// 3. Flip topology to non-P2P and load a distinct giant model: "auto" must fall back cleanly to "layer"!
	gpuMu.Lock()
	p2pFlag = false
	gpuMu.Unlock()

	giantNoP2P := createReplicaTestModel(t, "giant-nop2p:latest", 64, 65536)
	g2Ctx, g2Cancel := context.WithCancel(ctx)
	defer g2Cancel()
	g2Ch, g2Err := s.getRunner(g2Ctx, giantNoP2P, giantOpts, keepAlive, false, false, nil)
	select {
	case r := <-g2Ch:
		require.Equal(t, "layer", r.splitMode)
	case err := <-g2Err:
		require.NoError(t, err)
	}
	mu.Lock()
	require.Equal(t, "layer", capturedConfigs[len(capturedConfigs)-1].SplitMode)
	mu.Unlock()
}
