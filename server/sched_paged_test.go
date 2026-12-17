package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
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

type mockPagedLlamaServer struct {
	*mockLlm
	mu    sync.Mutex
	stats llm.KVPagedStats
}

func (m *mockPagedLlamaServer) FetchKVPagedStats(_ context.Context) (llm.KVPagedStats, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats, m.stats.Paged
}

func (m *mockPagedLlamaServer) setStats(st llm.KVPagedStats) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.stats = st
}

// TestSchedDynamicAutoConcurrencyAndPagedKVAdmission verifies Phase 3 dynamic concurrency:
// 1. With OLLAMA_NUM_PARALLEL=0 (auto), 8+ concurrent short requests dynamically batch onto a single GPU
//    without static 1-slot serialization or runner restarts, and without multiplying KV VRAM by 16x.
// 2. When live paged KV telemetry reports insufficient free+evictable tokens, incoming requests park in the
//    priority queue and dispatch immediately once KV pages are released.
// 3. /api/ps exposes live paged KV + Radix deduplication metrics from the runner.
func TestSchedDynamicAutoConcurrencyAndPagedKVAdmission(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "0") // auto mode
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond
	gpus := mockMultiGPUs(1, 32*format.GibiByte)
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return gpus
	}
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 64 * format.GibiByte, FreeMemory: 64 * format.GibiByte}
	}

	var pagedSrv *mockPagedLlamaServer
	var loadCalls int
	s.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _ []string, _ []string, opts api.Options, numParallel int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		loadCalls++
		require.GreaterOrEqual(t, numParallel, 8, "auto concurrency must provision a dynamic multi-slot pool (>= 8)")
		require.Equal(t, 4096, cfg.KVPoolTokens, "auto concurrency must NOT multiply KV pool VRAM by numParallel")
		base := &mockLlm{
			modelPath:     modelPath,
			vramSize:      4 * format.GibiByte,
			vramByGPU:     map[ml.DeviceID]uint64{assigned[0].DeviceID: 4 * format.GibiByte},
			contextLength: opts.NumCtx,
		}
		pagedSrv = &mockPagedLlamaServer{
			mockLlm: base,
			stats: llm.KVPagedStats{
				Paged:               true,
				PageSize:            16,
				TotalPages:          256,
				FreePages:           200,
				UsedPages:           56,
				PinnedPages:         16,
				EvictableRadixPages: 40,
				RadixCachedPages:    48,
				RadixHitTokens:      768,
				TotalTokens:         4096,
				FreeTokens:          3840, // (200 + 40) * 16
				UsedTokens:          256,  // 16 * 16
			},
		}
		return pagedSrv, nil
	}

	s.Run(ctx)

	m := createReplicaTestModel(t, "qwen-paged:latest", 1, 8192)
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	keepAlive := &api.Duration{Duration: 5 * time.Minute}

	// Admit 8 concurrent short requests dynamically on 1 GPU without restarts!
	cancels := make([]context.CancelFunc, 8)
	for i := range 8 {
		rCtx, rCancel := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, "shared system prompt + short query"))
		cancels[i] = rCancel
		ch, errCh := s.getRunner(rCtx, m, opts, keepAlive, false, false, nil)
		select {
		case runner := <-ch:
			require.NotNil(t, runner)
		case err := <-errCh:
			require.NoError(t, err)
		case <-ctx.Done():
			t.Fatalf("timed out admitting concurrent request %d", i)
		}
	}
	defer func() {
		for _, c := range cancels {
			if c != nil {
				c()
			}
		}
	}()

	require.Equal(t, 1, loadCalls, "all 8 concurrent requests must share the single paged GPU runner without reloading")

	// Simulate KV page pool saturation (0 free+evictable tokens!)
	pagedSrv.setStats(llm.KVPagedStats{
		Paged:       true,
		PageSize:    16,
		TotalPages:  256,
		FreePages:   0,
		UsedPages:   256,
		PinnedPages: 256,
		TotalTokens: 4096,
		FreeTokens:  0,
		UsedTokens:  4096,
	})

	satCtx, satCancel := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityHigh, "parked until KV pages free"))
	defer satCancel()
	satCh, satErrCh := s.getRunner(satCtx, m, opts, keepAlive, false, false, nil)

	require.Eventually(t, func() bool {
		return s.QueuedRequestCount() == 1
	}, time.Second, 5*time.Millisecond)

	// Verify /api/ps reports live 100% KV utilization while saturated
	gin.SetMode(gin.TestMode)
	srv := &Server{sched: s}
	wPs := httptest.NewRecorder()
	cPs, _ := gin.CreateTestContext(wPs)
	cPs.Request = httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	srv.PsHandler(cPs)
	require.Equal(t, http.StatusOK, wPs.Code)

	var psResp api.ProcessResponse
	require.NoError(t, json.Unmarshal(wPs.Body.Bytes(), &psResp))
	require.Len(t, psResp.Models, 1)
	require.Equal(t, 4096, psResp.Models[0].KVTotalTokens)
	require.Equal(t, 4096, psResp.Models[0].KVUsedTokens)
	require.Equal(t, 0, psResp.Models[0].KVFreeTokens)
	require.InDelta(t, 1.0, psResp.Models[0].KVUtilization, 1e-6)

	// Free pages on one completed request -> parked high-priority request immediately dispatches!
	pagedSrv.setStats(llm.KVPagedStats{
		Paged:               true,
		PageSize:            16,
		TotalPages:          256,
		FreePages:           64,
		UsedPages:           192,
		PinnedPages:         128,
		EvictableRadixPages: 64,
		RadixCachedPages:    96,
		RadixHitTokens:      1536,
		TotalTokens:         4096,
		FreeTokens:          2048,
		UsedTokens:          2048,
	})
	cancels[0]()
	cancels[0] = nil

	select {
	case r := <-satCh:
		require.NotNil(t, r)
	case err := <-satErrCh:
		require.NoError(t, err)
	case <-ctx.Done():
		t.Fatal("timed out waiting for parked request to dispatch after KV pages freed")
	}
}
