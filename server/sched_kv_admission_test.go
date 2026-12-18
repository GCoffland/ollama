package server

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// TestSchedBurstKVAdmissionQueuesConcurrentOverflow reproduces the 27B burst bug where
// 4 concurrent ~9,000-token requests (~36,000 tokens total > 32,768 kv_total_tokens)
// arrive simultaneously before llama-server has materialized prefill KV pages in /props
// (so /props still reports FreeTokens == 32,768).
// The scheduler must reserve in-flight KV budget on dispatch so overflow requests wait
// in the priority queue instead of over-admitting all 4 at once, while never deadlocking
// a single large request arriving on an idle runner.
func TestSchedBurstKVAdmissionQueuesConcurrentOverflow(t *testing.T) {
	t.Setenv("OLLAMA_NUM_PARALLEL", "0")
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

	s.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _ []string, _ []string, opts api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		base := &mockLlm{
			modelPath:     modelPath,
			vramSize:      18 * format.GibiByte,
			vramByGPU:     map[ml.DeviceID]uint64{assigned[0].DeviceID: 18 * format.GibiByte},
			contextLength: opts.NumCtx,
		}
		// Note: stats intentionally remain at FreeTokens=32768 to simulate the exact
		// pre-prefill window when 4 concurrent requests hit the server simultaneously.
		return &mockPagedLlamaServer{
			mockLlm: base,
			stats: llm.KVPagedStats{
				Paged:       true,
				PageSize:    16,
				TotalPages:  2048,
				FreePages:   2048,
				UsedPages:   0,
				TotalTokens: 32768,
				FreeTokens:  32768,
				UsedTokens:  0,
			},
		}, nil
	}

	s.Run(ctx)

	m := createReplicaTestModel(t, "qwen3.8:27b", 1, 65536)
	opts := api.DefaultOptions()
	opts.NumCtx = 32768
	keepAlive := &api.Duration{Duration: 5 * time.Minute}

	// Warm-load the runner first so all 4 burst requests hit an already-loaded runner
	// (matching live production traffic where the 27B model is already resident in VRAM).
	warmCtx, warmCancel := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityNormal, "warmup"))
	wCh, wErr := s.getRunner(warmCtx, m, opts, keepAlive, false, false, nil)
	select {
	case r := <-wCh:
		require.NotNil(t, r)
	case err := <-wErr:
		require.NoError(t, err)
	}
	warmCancel()
	require.Eventually(t, func() bool {
		models := s.loadedModels()
		return len(models) == 1 && models[0].inFlight == 0
	}, time.Second, 5*time.Millisecond)

	// ~36,000 bytes (~9,000-12,000 tokens each) -> 4x burst exceeds 32,768 total KV tokens,
	// even though each individual request fits comfortably inside 32,768.
	longDoc := strings.Repeat("Archival classification record row with metadata fields and identifiers.\n", 500)
	require.Greater(t, len(longDoc), 35000, "test payload must exceed the old 16 KiB chat prefix hash sample window")

	type handle struct {
		ch     chan *runnerRef
		errCh  chan error
		cancel context.CancelFunc
	}
	reqs := make([]handle, 4)
	for i := range 4 {
		rCtx, rCancel := context.WithCancel(
			WithRequestSchedulingMeta(ctx, RequestPriorityNormal, longDoc),
		)
		ch, errCh := s.getRunner(rCtx, m, opts, keepAlive, false, false, nil)
		reqs[i] = handle{ch: ch, errCh: errCh, cancel: rCancel}
	}
	defer func() {
		for _, h := range reqs {
			if h.cancel != nil {
				h.cancel()
			}
		}
	}()

	// Let scheduler drain pendingReqCh completely before checking admission count.
	time.Sleep(50 * time.Millisecond)

	// Verify ChatHandler-style bounded prefix sample + full prompt byte count does NOT truncate estimatedTokens at 16 KiB.
	chatMeta := schedulingMetaFromContext(WithRequestSchedulingMetaFull(ctx, RequestPriorityNormal, longDoc[:1024], len(longDoc), 256))
	require.Greater(t, chatMeta.estimatedTokens, 9000)

	// Overflow requests exceeding 32,768 combined KV budget MUST remain parked in priority queue!
	require.GreaterOrEqual(t, s.QueuedRequestCount(), 1, "overflow requests exceeding 32,768 combined KV budget must wait in priority queue")

	var admitted []int
	var queued []int
	for i, h := range reqs {
		select {
		case r := <-h.ch:
			require.NotNil(t, r)
			admitted = append(admitted, i)
		case err := <-h.errCh:
			require.NoError(t, err)
		default:
			queued = append(queued, i)
		}
	}
	require.GreaterOrEqual(t, len(admitted), 1)
	require.LessOrEqual(t, len(admitted), 3, "must not admit all 4 ~9k+ token requests simultaneously into a 32,768 KV pool")
	require.NotEmpty(t, queued)

	// Completing active requests must drain every queued request cleanly without error.
	for _, idx := range admitted {
		reqs[idx].cancel()
		reqs[idx].cancel = nil
	}
	for _, idx := range queued {
		select {
		case r := <-reqs[idx].ch:
			require.NotNil(t, r)
		case err := <-reqs[idx].errCh:
			require.NoError(t, err)
		case <-ctx.Done():
			t.Fatalf("queued request %d never dispatched after active requests completed", idx)
		}
		reqs[idx].cancel()
		reqs[idx].cancel = nil
	}

	// Liveness check: a single request whose character heuristic exceeds 32,768 tokens
	// MUST still dispatch onto an idle runner (so llama-server can check exact token length)
	// rather than deadlocking forever in the wait queue.
	hugeProse := strings.Repeat("prose ", 30000) // 180,000 bytes -> est > 32,768
	hugeCtx, hugeCancel := context.WithCancel(WithRequestSchedulingMeta(ctx, RequestPriorityHigh, hugeProse))
	defer hugeCancel()
	hCh, hErr := s.getRunner(hugeCtx, m, opts, keepAlive, false, false, nil)
	select {
	case r := <-hCh:
		require.NotNil(t, r)
	case err := <-hErr:
		require.NoError(t, err)
	case <-time.After(time.Second):
		t.Fatal("single oversized-estimate request deadlocked on idle runner")
	}
}
