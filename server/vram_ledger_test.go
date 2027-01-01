package server

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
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
)

type mockVirtualLlm struct {
	mockLlm
	mu         sync.Mutex
	status     llm.VRAMStatus
	trimCalls  int
	parkCalls  int
	unparkCall int
}

func (m *mockVirtualLlm) FetchVRAMStatus(_ context.Context) (llm.VRAMStatus, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.status, true
}

func (m *mockVirtualLlm) TrimVRAM(_ context.Context, req llm.VRAMTrimRequest) (llm.VRAMTrimResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.trimCalls++
	var freedKV, freedMM, freedRS uint64
	if req.KV && m.status.KVReclaimableBytes > 0 {
		freedKV = m.status.KVReclaimableBytes
		m.status.KVMappedBytes -= freedKV
		m.status.KVReclaimableBytes = 0
	}
	if req.MMProj && m.status.MMProjResident && m.status.MMProjInflight == 0 {
		freedMM = m.status.MMProjEstimatedBytes
		m.status.MMProjResident = false
	}
	if req.RS && m.status.RSReclaimableBytes > 0 {
		freedRS = m.status.RSReclaimableBytes
		m.status.RSMappedBytes -= freedRS
		m.status.RSReclaimableBytes = 0
	}
	return llm.VRAMTrimResponse{
		FreedBytes:       freedKV + freedMM + freedRS,
		FreedKVBytes:     freedKV,
		FreedMMProjBytes: freedMM,
		FreedRSBytes:     freedRS,
		Status:           m.status,
	}, nil
}

func (m *mockVirtualLlm) ParkWeights(_ context.Context, targetBytes uint64) (llm.VRAMParkResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.parkCalls++
	if m.status.ActiveSlots > 0 {
		return llm.VRAMParkResponse{}, errors.New("Tier 0 pinned: runner has active slots")
	}
	const gran = 2 * uint64(format.MebiByte)
	aligned := ((targetBytes + gran - 1) / gran) * gran
	freed := min(aligned, m.status.WeightsMappedBytes)
	m.status.WeightsMappedBytes -= freed
	m.status.WeightsParkedBytes += freed
	return llm.VRAMParkResponse{
		FreedBytes:         freed,
		WeightsParkedBytes: m.status.WeightsParkedBytes,
		Status:             m.status,
	}, nil
}

func (m *mockVirtualLlm) UnparkWeights(_ context.Context) (llm.VRAMUnparkResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.unparkCall++
	restored := m.status.WeightsParkedBytes
	m.status.WeightsMappedBytes += restored
	m.status.WeightsParkedBytes = 0
	return llm.VRAMUnparkResponse{
		RestoredBytes: restored,
		ElapsedMS:     120.0,
		Status:        m.status,
	}, nil
}

func TestVRAMBrokerTieredReclamationBorrowsPartialWeightsWithoutKillingIdleModel(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	gpuID := ml.DeviceID{ID: "0", Library: "ROCm"}

	// Active runner (Tier 0 pinned: refCount = 1) MUST NEVER have its weights parked!
	activeVirt := &mockVirtualLlm{
		mockLlm: mockLlm{
			vramSize:  16 * format.GibiByte,
			vramByGPU: map[ml.DeviceID]uint64{gpuID: 16 * format.GibiByte},
		},
		status: llm.VRAMStatus{
			VMMSupported:        true,
			WeightsVMM:          true,
			WeightsVirtualBytes: 15 * format.GibiByte,
			WeightsMappedBytes:  15 * format.GibiByte,
			ActiveSlots:         1,
		},
	}
	activeRunner := &runnerRef{
		llama:     activeVirt,
		modelKey:  "active-model",
		gpus:      []ml.DeviceID{gpuID},
		refCount:  1, // Tier 0 PINNED!
		vramSize:  16 * format.GibiByte,
		totalSize: 16 * format.GibiByte,
	}
	activeRunner.model.Store(&Model{Name: "active:latest", ShortName: "active:latest", ModelPath: "active-model"})

	// Idle 8-bit 27B runner holding:
	// - Tier 1: 256 MiB reclaimable unpinned KV
	// - Tier 2: 896 MiB resident idle mmproj
	// - Tier 3: 27 GiB VMM weights (idle, refCount = 0 -> eligible for partial tail parking!)
	idleVirt := &mockVirtualLlm{
		mockLlm: mockLlm{
			vramSize:  30 * format.GibiByte,
			vramByGPU: map[ml.DeviceID]uint64{gpuID: 30 * format.GibiByte},
		},
		status: llm.VRAMStatus{
			VMMSupported:         true,
			KVVMM:                true,
			KVVirtualBytes:       2 * format.GibiByte,
			KVMappedBytes:        320 * format.MebiByte,
			KVPinnedBytes:        64 * format.MebiByte,
			KVReclaimableBytes:   256 * format.MebiByte,
			MMProjConfigured:     true,
			MMProjLazy:           true,
			MMProjResident:       true,
			MMProjEstimatedBytes: 896 * format.MebiByte,
			WeightsVMM:           true,
			WeightsVirtualBytes:  27 * format.GibiByte,
			WeightsMappedBytes:   27 * format.GibiByte,
		},
	}
	idleRunner := &runnerRef{
		llama:     idleVirt,
		modelKey:  "idle-qwen-27b",
		gpus:      []ml.DeviceID{gpuID},
		refCount:  0,
		vramSize:  30 * format.GibiByte,
		totalSize: 31 * format.GibiByte,
	}
	idleRunner.model.Store(&Model{Name: "qwen3.8:27b-q8_0", ShortName: "qwen3.8:27b-q8_0", ModelPath: "idle-qwen-27b"})

	s.loadedMu.Lock()
	s.addLoadedRunnerLocked(activeRunner)
	s.addLoadedRunnerLocked(idleRunner)
	s.loadedMu.Unlock()

	// Need 1,664 MiB for co-resident embedding model:
	// Tier 1 (256 MiB KV) + Tier 2 (896 MiB mmproj) = 1,152 MiB, leaving 512 MiB deficit ->
	// Tier 3 must park exactly 512 MiB from idleRunner's weight tail, touch 0 bytes of activeRunner's weights,
	// and keep idleRunner loaded!
	wantBytes := uint64(1664 * format.MebiByte)
	freed := s.reclaimVRAMForLoad(ctx, "embed-model", wantBytes)
	require.GreaterOrEqual(t, freed, wantBytes)

	require.Equal(t, 0, activeVirt.parkCalls, "Tier 0 invariant violated: active runner must never be parked")
	require.Equal(t, 1, idleVirt.trimCalls, "expected Tier 1+2 trim on idle runner")
	require.Equal(t, 1, idleVirt.parkCalls, "expected Tier 3 partial weight parking on idle runner")
	require.Equal(t, uint64(512*format.MebiByte), idleVirt.status.WeightsParkedBytes)
	require.False(t, idleRunner.unloaded, "idle runner process must stay alive during Tier 3 partial weight parking")

	// Verify loadedModels() (/api/ps) reports reduced mapped physical SizeVRAM and exact parked telemetry!
	loaded := s.loadedModels()
	var foundIdle *loadedModel
	for i := range loaded {
		if loaded[i].model.ModelPath == "idle-qwen-27b" {
			foundIdle = &loaded[i]
			break
		}
	}
	require.NotNil(t, foundIdle)
	require.Equal(t, uint64(512*format.MebiByte), foundIdle.vramParkedBytes)
	require.Less(t, foundIdle.sizeVRAM, int64(30*format.GibiByte), "SizeVRAM must subtract unmapped VMM KV + parked weight bytes")

	// Waking the parked 27B runner must unpark its 512 MiB tail weights and set the 4 * T_wake residency quantum!
	require.NoError(t, s.wakeParkedRunnerIfNeeded(ctx, idleRunner))
	require.Equal(t, 1, idleVirt.unparkCall)
	require.Equal(t, uint64(0), idleRunner.weightsParkedBytes)
	require.True(t, idleRunner.residencyHoldUntil.After(time.Now()), "expected 4 * T_wake anti-thrash residency hold quantum")
}

func TestSchedulerBatchAffinityResidencyQuantumAndAntiStarvationAging(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	s := InitScheduler(ctx)
	agingMS := 60
	_, err := s.ApplyAdminConfig(RuntimeAdminConfig{AgingDeadlineMS: &agingMS})
	require.NoError(t, err)

	modelA := &Model{Name: "model-a", ModelPath: "path-a"}
	modelB := &Model{Name: "model-b", ModelPath: "path-b"}

	// Model A is currently resident & unparked in VRAM.
	runnerA := &runnerRef{
		llama:    &mockLlm{modelPath: "path-a"},
		modelKey: "path-a",
	}
	runnerA.model.Store(modelA)
	s.loadedMu.Lock()
	s.addLoadedRunnerLocked(runnerA)
	s.loadedMu.Unlock()

	now := time.Now()
	// Enqueue B1 first (fresh, not yet aged out), then A1 and A2 for resident Model A.
	reqB1 := &LlmRequest{ctx: ctx, model: modelB, enqueuedAt: now.Add(-10 * time.Millisecond), errCh: make(chan error, 1)}
	reqA1 := &LlmRequest{ctx: ctx, model: modelA, enqueuedAt: now.Add(-5 * time.Millisecond), errCh: make(chan error, 1)}
	reqA2 := &LlmRequest{ctx: ctx, model: modelA, enqueuedAt: now.Add(-2 * time.Millisecond), errCh: make(chan error, 1)}
	reqB2 := &LlmRequest{ctx: ctx, model: modelB, enqueuedAt: now.Add(-1 * time.Millisecond), errCh: make(chan error, 1)}

	s.enqueueWaiter(reqB1)
	s.enqueueWaiter(reqA1)
	s.enqueueWaiter(reqA2)
	s.enqueueWaiter(reqB2)

	// 1. Before aging deadline (10ms < 60ms): work-conserving batch-affinity must put resident Model A (A1, A2) FIRST!
	order1 := s.orderedWaitQueueSnapshot()
	require.Len(t, order1, 4)
	require.Equal(t, "path-a", schedulerModelKey(order1[0].model))
	require.Equal(t, "path-a", schedulerModelKey(order1[1].model))
	require.Equal(t, "path-b", schedulerModelKey(order1[2].model))
	require.Equal(t, "path-b", schedulerModelKey(order1[3].model))

	// 2. Once B1 crosses the 60ms aging deadline, Model B promotes ahead of Model A AND batches B1 + B2 together!
	reqB1.enqueuedAt = now.Add(-80 * time.Millisecond)
	order2 := s.orderedWaitQueueSnapshot()
	require.Len(t, order2, 4)
	require.Equal(t, reqB1, order2[0], "aged Model B request B1 must promote to front")
	require.Equal(t, reqB2, order2[1], "queued Model B request B2 must batch-drain alongside promoted B1")
	require.Equal(t, reqA1, order2[2])
	require.Equal(t, reqA2, order2[3])
}

func TestReplicaCostRouterTransferVsRecomputeAndUnparkPenalty(t *testing.T) {
	// Verify L2 DMA restore beats recompute above 128 tokens while recompute wins on tiny <128-token prompts.
	require.Less(t, estimatePrefixRestoreOrRecomputeMS(16000, true), estimatePrefixRecomputeMS(16000))
	require.Equal(t, estimatePrefixRecomputeMS(64), estimatePrefixRestoreOrRecomputeMS(64, true))

	// Between two idle replicas of the same model, an unparked replica beats a partially parked replica.
	rParked := &runnerRef{
		llama:              &mockLlm{},
		numParallel:        2,
		vramLiveTelemetry:  true,
		weightsParkedBytes: 2 * uint64(format.GibiByte),
	}
	rHot := &runnerRef{
		llama:              &mockLlm{},
		numParallel:        2,
		vramLiveTelemetry:  true,
		weightsParkedBytes: 0,
	}
	req := &LlmRequest{
		opts:         api.DefaultOptions(),
		prefixHashes: ComputePromptPrefixHashes("system prompt shared across coding turns"),
	}
	best := selectBestReplica([]*runnerRef{rParked, rHot}, req, true)
	require.Equal(t, rHot, best, "router must prefer unparked replica over partially parked replica")
}

// Compile-time check that newServerFn signatures still compile cleanly with gguf.Model.
var _ *gguf.Model

func writeExecutableLlamaGGUFForServerTest(t *testing.T, nLayer, nEmbd, nHead, nFF, nCtxTrain int) string {
	t.Helper()
	const nVocab = 260
	f32Tensor := func(seed uint32, name string, dims ...uint64) *gguftest.Tensor {
		elems := uint64(1)
		shape := make([]uint64, len(dims))
		for i, d := range dims {
			shape[i] = d
			elems *= d
		}
		buf := make([]byte, elems*4)
		state := seed + 1
		for i := uint64(0); i < elems; i++ {
			state = state*1664525 + 1013904223
			val := (float32(int32(state>>16)-32768) / 32768.0) * 0.02
			if len(dims) == 1 {
				val = 1.0
			}
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(val))
		}
		return &gguftest.Tensor{
			Name:     name,
			Type:     gguf.TensorTypeF32,
			Shape:    shape,
			WriterTo: strings.NewReader(string(buf)),
		}
	}
	toks := make([]string, nVocab)
	scores := make([]float32, nVocab)
	tokTypes := make([]int32, nVocab)
	toks[0], tokTypes[0] = "<unk>", 2
	toks[1], tokTypes[1] = "<s>", 3
	toks[2], tokTypes[2] = "</s>", 3
	toks[3], tokTypes[3] = "\n", 1
	// Full 256 byte-fallback tokens (<0x00>..<0xFF>, token_type=6 BYTE) so SPM tokenizes any string without exception.
	for b := range 256 {
		toks[4+b] = fmt.Sprintf("<0x%02X>", b)
		tokTypes[4+b] = 6
	}
	tensors := []*gguftest.Tensor{
		f32Tensor(1, "token_embd.weight", uint64(nEmbd), nVocab),
		f32Tensor(2, "output_norm.weight", uint64(nEmbd)),
		f32Tensor(3, "output.weight", uint64(nEmbd), nVocab),
	}
	for l := range nLayer {
		base := uint32((l + 1) * 100)
		pfx := fmt.Sprintf("blk.%d.", l)
		tensors = append(tensors,
			f32Tensor(base+1, pfx+"attn_norm.weight", uint64(nEmbd)),
			f32Tensor(base+2, pfx+"attn_q.weight", uint64(nEmbd), uint64(nEmbd)),
			f32Tensor(base+3, pfx+"attn_k.weight", uint64(nEmbd), uint64(nEmbd)),
			f32Tensor(base+4, pfx+"attn_v.weight", uint64(nEmbd), uint64(nEmbd)),
			f32Tensor(base+5, pfx+"attn_output.weight", uint64(nEmbd), uint64(nEmbd)),
			f32Tensor(base+6, pfx+"ffn_norm.weight", uint64(nEmbd)),
			f32Tensor(base+7, pfx+"ffn_gate.weight", uint64(nEmbd), uint64(nFF)),
			f32Tensor(base+8, pfx+"ffn_up.weight", uint64(nEmbd), uint64(nFF)),
			f32Tensor(base+9, pfx+"ffn_down.weight", uint64(nFF), uint64(nEmbd)),
		)
	}
	path, _ := createBinFile(t, gguftest.KV{
		"general.architecture":                   "llama",
		"llama.context_length":                   uint32(nCtxTrain),
		"llama.embedding_length":                 uint32(nEmbd),
		"llama.feed_forward_length":              uint32(nFF),
		"llama.block_count":                      uint32(nLayer),
		"llama.attention.head_count":             uint32(nHead),
		"llama.attention.head_count_kv":          uint32(nHead),
		"llama.attention.layer_norm_rms_epsilon": float32(1e-5),
		"llama.rope.freq_base":                   float32(10000.0),
		"tokenizer.ggml.model":                   "llama",
		"tokenizer.ggml.tokens":                  toks,
		"tokenizer.ggml.scores":                  scores,
		"tokenizer.ggml.token_type":              tokTypes,
		"tokenizer.ggml.bos_token_id":            uint32(1),
		"tokenizer.ggml.eos_token_id":            uint32(2),
		"tokenizer.ggml.unknown_token_id":        uint32(0),
	}, tensors)
	return path
}

func TestLiveSchedulerAndLlamaServerEndToEndOnGPU(t *testing.T) {
	buildLibDir, err := filepath.Abs(filepath.Join("..", "build", "lib", "ollama"))
	require.NoError(t, err)
	rocmDir := filepath.Join(buildLibDir, "rocm_v7_2")
	if _, err := os.Stat(filepath.Join(buildLibDir, "llama-server")); err != nil {
		t.Skip("compiled build/lib/ollama/llama-server not present")
	}
	if _, err := os.Stat(filepath.Join(rocmDir, "libggml-hip.so")); err != nil {
		t.Skip("compiled build/lib/ollama/rocm_v7_2/libggml-hip.so not present")
	}

	origWD, err := os.Getwd()
	require.NoError(t, err)
	repoRoot := filepath.Dir(filepath.Dir(filepath.Dir(buildLibDir)))
	require.NoError(t, os.Chdir(repoRoot))
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	origLibPath := ml.LibOllamaPath
	ml.LibOllamaPath = buildLibDir
	t.Cleanup(func() { ml.LibOllamaPath = origLibPath })

	t.Setenv("OLLAMA_LIBRARY_PATH", buildLibDir)
	t.Setenv("GGML_BACKEND_PATH", filepath.Join(rocmDir, "libggml-hip.so"))
	t.Setenv("LD_LIBRARY_PATH", strings.Join([]string{buildLibDir, rocmDir, "/opt/rocm/lib", "/opt/rocm/lib/rocm_sysdeps/lib"}, ":"))
	t.Setenv("OLLAMA_GPU_ONLY", "")

	ctx, cancel := context.WithTimeout(t.Context(), 75*time.Second)
	defer cancel()
	s := InitScheduler(ctx)
	gpus := s.getGpuFn(ctx, nil)
	if len(gpus) == 0 {
		t.Skip("no live GPU discovered for end-to-end scheduler test")
	}
	defer s.unloadAllRunners()
	s.Run(ctx)

	// Verify out-of-the-box admin config defaults
	cfg := s.CurrentAdminConfig()
	require.NotNil(t, cfg.GPUOnly)
	require.True(t, *cfg.GPUOnly)
	require.NotNil(t, cfg.AgingDeadlineMS)
	require.Equal(t, 20000, *cfg.AgingDeadlineMS)

	pathA := writeExecutableLlamaGGUFForServerTest(t, 4, 512, 8, 1536, 65536)
	pathB := writeExecutableLlamaGGUFForServerTest(t, 2, 256, 4, 768, 16384)
	modelA := &Model{Name: "live-a:latest", ShortName: "live-a:latest", ModelPath: pathA}
	modelB := &Model{Name: "live-b:latest", ShortName: "live-b:latest", ModelPath: pathB}

	keepAlive := &api.Duration{Duration: 5 * time.Minute}

	runCompletion := func(m *Model, numCtx int, prompt string) (int, string) {
		reqCtx, reqDone := context.WithCancel(ctx)
		defer reqDone()
		opts := api.DefaultOptions()
		opts.NumCtx = numCtx
		opts.NumPredict = 5
		opts.Temperature = 0
		opts.Seed = 42

		rCh, errCh := s.getRunner(reqCtx, m, opts, keepAlive, false, true, nil)
		var r *runnerRef
		select {
		case r = <-rCh:
		case rErr := <-errCh:
			require.NoError(t, rErr)
		}
		pid := r.llama.Pid()
		var out strings.Builder
		cErr := r.llama.Completion(reqCtx, llm.CompletionRequest{
			Prompt:  prompt,
			Options: &opts,
		}, func(cr llm.CompletionResponse) {
			out.WriteString(cr.Content)
		})
		require.NoError(t, cErr)
		return pid, out.String()
	}

	// 1. Load Model A at num_ctx=32768 and run real GPU completion.
	pidA1, outA1 := runCompletion(modelA, 32768, "t2 t3 t4 t5 t6")
	require.Greater(t, pidA1, 0)
	require.NotEmpty(t, outA1)

	// 2. Call Model A at smaller num_ctx=4096 -> MUST reuse the exact same llama-server process (zero restart!).
	pidA2, outA2 := runCompletion(modelA, 4096, "t2 t3 t4 t5 t6")
	require.Equal(t, pidA1, pidA2, "shared-resource runner must not restart when per-request num_ctx varies within capacity")
	require.Equal(t, outA1, outA2)

	// 3. Load co-resident Model B alongside Model A on the same GPU -> both stay resident!
	pidB1, outB1 := runCompletion(modelB, 4096, "t2 t3 t4")
	require.Greater(t, pidB1, 0)
	require.NotEmpty(t, outB1)
	require.Len(t, s.loadedModels(), 2, "both Model A and Model B must co-reside simultaneously on GPU")

	// 4. Exercise live Tier 1-3 reclamation across real C++ llama-server processes:
	// borrow >= 8 MiB from idle Model A without killing pidA1!
	freed := s.reclaimVRAMForLoad(ctx, schedulerModelKey(modelB), 8*uint64(format.MebiByte))
	require.GreaterOrEqual(t, freed, uint64(8*format.MebiByte))

	var snapA *loadedModel
	for _, lm := range s.loadedModels() {
		if lm.model.ModelPath == pathA {
			lmCopy := lm
			snapA = &lmCopy
			break
		}
	}
	require.NotNil(t, snapA)
	require.Greater(t, snapA.vramParkedBytes, uint64(0), "expected live C++ VMM weight slabs parked on Model A")
	require.Less(t, snapA.sizeVRAM, int64(snapA.vramVirtualBytes), "PsHandler SizeVRAM must reflect reduced physical mapped VRAM")

	// 5. Dispatch another completion to parked Model A -> Scheduler wakes & unparks Model A automatically
	// (using the 2x16 MiB pinned DMA ring, measuring live PCIe H2D rate, preserving pidA1, and producing bit-identical greedy output)!
	pidA3, outA3 := runCompletion(modelA, 8192, "t2 t3 t4 t5 t6")
	require.Equal(t, pidA1, pidA3, "Tier 3 partial weight park+wake must keep original llama-server PID alive")
	require.Equal(t, outA1, outA3, "greedy output after live GPU VMM weight park+wake must be bit-identical")

	// Verify authoritative JSON telemetry (TotalLayers=5, GPULayers=5, Devices!=empty) and live measured PCIe rate!
	s.loadedMu.Lock()
	repA := s.loaded[schedulerModelKey(modelA)][0]
	s.loadedMu.Unlock()
	repA.refMu.Lock()
	gotLayers := repA.vramStatus.TotalLayers
	gotGPULayers := repA.vramStatus.GPULayers
	gotDevCount := len(repA.vramStatus.Devices)
	gotPCIe := repA.measuredPCIeBytesPerMS
	repA.refMu.Unlock()
	require.Equal(t, 5, gotLayers)
	require.Equal(t, 5, gotGPULayers)
	require.Greater(t, gotDevCount, 0)
	require.Greater(t, gotPCIe, 0.0, "expected live measured PCIe H2D throughput from UnparkWeights")
}

func TestPsPhysicalSize100PercentGPUAndRetryQueueSuperseding(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	gpuID := ml.DeviceID{ID: "0", Library: "ROCm"}

	// 1. Verify 100% GPU runner with unmapped VMM KV + parked weights sets lm.size == lm.sizeVRAM
	// so ollama ps reports "100% GPU (... parked)" instead of bogus "6%/94% CPU/GPU".
	virt := &mockVirtualLlm{
		mockLlm: mockLlm{
			vramSize:  31 * format.GibiByte,
			totalSize: 31 * format.GibiByte,
			vramByGPU: map[ml.DeviceID]uint64{gpuID: 31 * format.GibiByte},
		},
		status: llm.VRAMStatus{
			VMMSupported:        true,
			KVVMM:               true,
			KVVirtualBytes:      2 * format.GibiByte,
			KVMappedBytes:       128 * format.MebiByte,
			WeightsVMM:          true,
			WeightsVirtualBytes: 28 * format.GibiByte,
			WeightsMappedBytes:  (28 * format.GibiByte) - (512 * format.MebiByte),
			WeightsParkedBytes:  512 * format.MebiByte,
		},
	}
	r := &runnerRef{
		llama:     virt,
		modelKey:  "qwen38-27b",
		gpus:      []ml.DeviceID{gpuID},
		vramSize:  31 * format.GibiByte,
		totalSize: 31 * format.GibiByte,
	}
	r.model.Store(&Model{Name: "qwen3.8:27b", ShortName: "qwen3.8:27b", ModelPath: "qwen38-27b"})
	s.loadedMu.Lock()
	s.addLoadedRunnerLocked(r)
	s.loadedMu.Unlock()

	loaded := s.loadedModels()
	require.Len(t, loaded, 1)
	require.Equal(t, loaded[0].sizeVRAM, loaded[0].size, "100% GPU VMM model must report physical Size == SizeVRAM")
	require.Equal(t, uint64(31*format.GibiByte), loaded[0].vramVirtualBytes)
	require.Equal(t, uint64(512*format.MebiByte), loaded[0].vramParkedBytes)

	// 2. Verify Retry Queue Superseding: when the same client sends Retry #2 for the exact same request
	// (same clientID + same requestDigest) while Attempt #1 is still queued in waitQueue, Attempt #1 is
	// superseded immediately with context.Canceled (499) so duplicate zombie retries never pile up!
	m := &Model{Name: "qwen3.8:27b", ModelPath: "qwen38-27b"}
	attempt1 := &LlmRequest{
		ctx:           ctx,
		model:         m,
		clientID:      "192.0.2.84",
		requestDigest: 0xdeadbeefcafe0001,
		enqueuedAt:    time.Now().Add(-10 * time.Second),
		errCh:         make(chan error, 1),
	}
	retry2 := &LlmRequest{
		ctx:             ctx,
		model:           m,
		clientID:        "192.0.2.84",
		requestDigest:   0xdeadbeefcafe0001,
		isExplicitRetry: true,
		errCh:           make(chan error, 1),
	}
	s.enqueueWaiter(attempt1)
	s.enqueueWaiter(retry2)

	snap := s.orderedWaitQueueSnapshot()
	require.Len(t, snap, 1, "retry from same client with identical requestDigest must supersede stale queued attempt")
	require.Equal(t, retry2, snap[0])
	select {
	case err1 := <-attempt1.errCh:
		require.ErrorIs(t, err1, context.Canceled)
	default:
		t.Fatal("superseded attempt1 did not receive context.Canceled")
	}

	// 2b. Simultaneous parallel burst delayed >= 5s before entering waitQueue MUST NOT cancel each other,
	// and re-parking an older request (lower enqueueSeq) MUST NOT cancel a newer queued request!
	sBurst := InitScheduler(ctx)
	burstTime := time.Now().Add(-8 * time.Second)
	b1 := &LlmRequest{ctx: ctx, model: m, clientID: "192.0.2.84", requestDigest: 0x1111, enqueueSeq: 10, enqueuedAt: burstTime, errCh: make(chan error, 1)}
	b2 := &LlmRequest{ctx: ctx, model: m, clientID: "192.0.2.84", requestDigest: 0x1111, enqueueSeq: 11, enqueuedAt: burstTime.Add(50 * time.Millisecond), errCh: make(chan error, 1)}
	sBurst.enqueueWaiter(b1)
	sBurst.enqueueWaiter(b2)
	require.Len(t, sBurst.orderedWaitQueueSnapshot(), 2, "simultaneous parallel burst must never self-cancel even if delayed >= 5s")

	newer := &LlmRequest{ctx: ctx, model: m, clientID: "192.0.2.84", requestDigest: 0x1111, enqueueSeq: 20, enqueuedAt: time.Now(), errCh: make(chan error, 1)}
	sBurst.removeWaiter(b1)
	sBurst.removeWaiter(b2)
	sBurst.enqueueWaiter(newer)
	// Re-parking older b1 (enqueueSeq 10 < 20) must NOT supersede newer (enqueueSeq 20)!
	sBurst.enqueueWaiter(b1)
	require.Len(t, sBurst.orderedWaitQueueSnapshot(), 2, "re-parked older request must never cancel a newer request")

	// 2c. Independent live callers behind a shared NAT/gateway IP (isExplicitRetry=false) >= 5s apart
	// MUST NOT cancel each other, and retryClientIdentity must use RemoteAddr rather than spoofable X-Forwarded-For!
	sShared := InitScheduler(ctx)
	u1 := &LlmRequest{ctx: ctx, model: m, clientID: "192.0.2.84", requestDigest: 0x2222, enqueuedAt: time.Now().Add(-12 * time.Second), errCh: make(chan error, 1)}
	u2 := &LlmRequest{ctx: ctx, model: m, clientID: "192.0.2.84", requestDigest: 0x2222, isExplicitRetry: false, errCh: make(chan error, 1)}
	sShared.enqueueWaiter(u1)
	sShared.enqueueWaiter(u2)
	require.Len(t, sShared.orderedWaitQueueSnapshot(), 2, "non-retry requests sharing a gateway IP must not cancel live peers")

	gin.SetMode(gin.TestMode)
	wRec := httptest.NewRecorder()
	cTest, _ := gin.CreateTestContext(wRec)
	httpReq := httptest.NewRequest("POST", "/api/chat", nil)
	httpReq.RemoteAddr = "192.0.2.84:54321"
	httpReq.Header.Set("X-Forwarded-For", "192.0.2.99")
	cTest.Request = httpReq
	cid, isRetry := retryClientIdentity(cTest)
	require.Equal(t, "192.0.2.84", cid, "retryClientIdentity must ignore spoofable X-Forwarded-For")
	require.False(t, isRetry)
	httpReq.Header.Set("X-Stainless-Retry-Count", "2")
	cid, isRetry = retryClientIdentity(cTest)
	require.Equal(t, "192.0.2.84", cid)
	require.True(t, isRetry)

	// 3. Non-idle selectBestReplica(..., requireIdle=false) must NEVER select a runner with parked weights!
	parkedBusy := &runnerRef{
		llama:              &mockLlm{},
		numParallel:        4,
		vramLiveTelemetry:  true,
		weightsParkedBytes: 512 * uint64(format.MebiByte),
	}
	require.Nil(t, selectBestReplica([]*runnerRef{parkedBusy}, &LlmRequest{opts: api.DefaultOptions()}, false),
		"non-idle selectBestReplica must never dispatch onto a runner with unmapped parked weights")

	// 4. End-to-end embedding -> large 28 GiB (>80% of 32 GiB!) load order co-residency via real s.load():
	// Pass 1 returns needEvict=true with exact vmmRequiredDeficit (including freeReserve);
	// after reclaimVRAMForLoad parks tail slabs on idle embedding donor, Pass 2 s.load(..., requireFull=true)
	// MUST succeed (needEvict=false) without hitting the legacy 80% non-gpuOnly eviction threshold!
	t.Setenv("OLLAMA_GPU_ONLY", "true")
	sCo := InitScheduler(ctx)
	embedVirt := &mockVirtualLlm{
		mockLlm: mockLlm{
			vramSize:  1536 * format.MebiByte,
			totalSize: 1536 * format.MebiByte,
			vramByGPU: map[ml.DeviceID]uint64{gpuID: 1536 * format.MebiByte},
		},
		status: llm.VRAMStatus{
			VMMSupported:        true,
			WeightsVMM:          true,
			WeightsVirtualBytes: 1280 * format.MebiByte,
			WeightsMappedBytes:  1280 * format.MebiByte,
		},
	}
	embedRunner := &runnerRef{
		llama:     embedVirt,
		modelKey:  "embed-donor",
		gpus:      []ml.DeviceID{gpuID},
		vramSize:  1536 * format.MebiByte,
		totalSize: 1536 * format.MebiByte,
	}
	embedRunner.model.Store(&Model{Name: "embed:0.6b", ShortName: "embed:0.6b", ModelPath: "embed-donor"})
	sCo.loadedMu.Lock()
	sCo.addLoadedRunnerLocked(embedRunner)
	sCo.loadedMu.Unlock()

	sCo.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{modelPath: modelPath}, nil
	}
	bigPath := writeExecutableLlamaGGUFForServerTest(t, 2, 128, 4, 256, 65536)
	require.NoError(t, os.Truncate(bigPath, 29_500_000_000)) // ~27.47 GiB (> 80% of 32 GiB!)
	bigModel := &Model{
		Name:      "big-27b:q8",
		ShortName: "big-27b:q8",
		ModelPath: bigPath,
	}
	sysInfo := ml.SystemInfo{TotalMemory: 128 * format.GibiByte, FreeMemory: 100 * format.GibiByte}
	gpusBefore := []ml.DeviceInfo{{
		DeviceID:    gpuID,
		Name:        "ROCm0",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  (32 * format.GibiByte) - (1536 * format.MebiByte), // 30.5 GiB free initially
	}}
	// Make bigPath slightly tighter so Pass 1 needs ~900 MiB from embedRunner
	require.NoError(t, os.Truncate(bigPath, int64(30*format.GibiByte+256*format.MebiByte)))
	optsBig := api.DefaultOptions()
	optsBig.NumCtx = 4096
	reqBig := &LlmRequest{
		ctx:       ctx,
		model:     bigModel,
		opts:      optsBig,
		successCh: make(chan *runnerRef, 1),
		errCh:     make(chan error, 1),
	}
	needEvict1 := sCo.load(reqBig, sysInfo, gpusBefore, true)
	require.True(t, needEvict1, "Pass 1 must request VMM reclamation before loading 30.25 GiB model into 30.5 GiB free")
	require.Greater(t, reqBig.vmmRequiredDeficit, uint64(512*format.MebiByte), "vmmRequiredDeficit must include runtime scratch reserve")

	reqBig.vmmReclaimAttempted = true
	freed := sCo.reclaimVRAMForLoad(ctx, schedulerModelKey(bigModel), reqBig.vmmRequiredDeficit)
	require.GreaterOrEqual(t, freed, reqBig.vmmRequiredDeficit)

	gpusAfter := []ml.DeviceInfo{{
		DeviceID:    gpuID,
		Name:        "ROCm0",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  gpusBefore[0].FreeMemory + freed,
	}}
	needEvict2 := sCo.load(reqBig, sysInfo, gpusAfter, true)
	require.False(t, needEvict2, "Pass 2 after VMM partial weight park MUST load without evicting donor runner on 80%% check")
}

type blockingLoadLlm struct {
	mockLlm
	loadStarted chan struct{}
	releaseLoad <-chan struct{}
}

func (b *blockingLoadLlm) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	select {
	case b.loadStarted <- struct{}{}:
	default:
	}
	select {
	case <-ctx.Done():
		return nil, fmt.Errorf("timed out waiting for llama-server to start: %w", ctx.Err())
	case <-b.releaseLoad:
	}
	return b.mockLlm.Load(ctx, systemInfo, gpus, requireFull)
}

func (b *blockingLoadLlm) WaitUntilRunning(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return nil
}

func TestSharedModelLoadSurvivesHeadWaiterTimeout(t *testing.T) {
	schedCtx, cancelSched := context.WithCancel(context.Background())
	defer cancelSched()

	ggufPath := writeExecutableLlamaGGUFForServerTest(t, 2, 128, 4, 256, 4096)
	m := &Model{
		Name:      "qwen3.8:27b-mtp-q8_0",
		ShortName: "qwen3.8:27b-mtp-q8_0",
		ModelPath: ggufPath,
	}
	gpuID := ml.DeviceID{ID: "0", Library: "ROCm"}
	fakeGPUs := []ml.DeviceInfo{{
		DeviceID:    gpuID,
		Name:        "ROCm0",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  31 * format.GibiByte,
	}}
	sysInfo := ml.SystemInfo{TotalMemory: 128 * format.GibiByte, FreeMemory: 96 * format.GibiByte}

	// Case 1: When the ONLY client waiting for a model disconnects mid-load, load MUST still abort promptly.
	sSole := InitScheduler(schedCtx)
	soleStarted := make(chan struct{}, 1)
	soleRelease := make(chan struct{})
	defer close(soleRelease)
	sSole.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return fakeGPUs }
	sSole.getSystemInfoFn = func() ml.SystemInfo { return sysInfo }
	sSole.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &blockingLoadLlm{
			mockLlm:     mockLlm{modelPath: ggufPath, vramSize: 4 * format.GibiByte, totalSize: 4 * format.GibiByte},
			loadStarted: soleStarted,
			releaseLoad: soleRelease,
		}, nil
	}
	sSole.Run(schedCtx)

	soleCtx, cancelSole := context.WithCancel(schedCtx)
	_, soleErrCh := sSole.getRunner(soleCtx, m, api.DefaultOptions(), &api.Duration{Duration: 5 * time.Minute}, true, true, nil)
	<-soleStarted
	cancelSole()
	select {
	case err := <-soleErrCh:
		require.ErrorIs(t, err, context.Canceled, "sole waiter disconnect must abort load promptly")
	case <-time.After(2 * time.Second):
		t.Fatal("sole waiter disconnect did not abort model load")
	}

	// Case 2: Head waiter reqA (even with keep_alive == 0 and OLLAMA_NUM_PARALLEL == 1 on a 2-GPU host!)
	// times out mid-load while live waiter reqB is queued for the same model:
	// the in-progress load MUST NOT abort, newServerFn MUST only run ONCE (reusing idleBest rather than
	// scaling out a redundant replica onto GPU 1), and reqB MUST receive the runner race-free!
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	twoGPUs := []ml.DeviceInfo{
		{
			DeviceID:    gpuID,
			Name:        "ROCm0",
			TotalMemory: 32 * format.GibiByte,
			FreeMemory:  31 * format.GibiByte,
		},
		{
			DeviceID:    ml.DeviceID{ID: "1", Library: "ROCm"},
			Name:        "ROCm1",
			TotalMemory: 32 * format.GibiByte,
			FreeMemory:  31 * format.GibiByte,
		},
	}
	schedCtx2, cancelSched2 := context.WithCancel(context.Background())
	defer cancelSched2()
	sShared := InitScheduler(schedCtx2)
	sharedStarted := make(chan struct{}, 4)
	sharedRelease := make(chan struct{})
	var spawnCount atomic.Int32
	sShared.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return twoGPUs }
	sShared.getSystemInfoFn = func() ml.SystemInfo { return sysInfo }
	sShared.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
		spawnCount.Add(1)
		return &blockingLoadLlm{
			mockLlm:     mockLlm{modelPath: ggufPath, vramSize: 4 * format.GibiByte, totalSize: 4 * format.GibiByte, contextLength: 4096},
			loadStarted: sharedStarted,
			releaseLoad: sharedRelease,
		}, nil
	}
	sShared.Run(schedCtx2)

	ctxA, cancelA := context.WithCancel(schedCtx2)
	ctxB, cancelB := context.WithCancel(schedCtx2)
	defer cancelB()

	_, _ = sShared.getRunner(ctxA, m, api.DefaultOptions(), &api.Duration{Duration: 0}, true, true, nil)
	<-sharedStarted
	// Enqueue live waiter B while A's model load is mid-flight, then cancel A (simulating A's 2m HTTP timeout).
	succB, errB := sShared.getRunner(ctxB, m, api.DefaultOptions(), &api.Duration{Duration: 5 * time.Minute}, true, true, nil)
	cancelA()
	time.Sleep(120 * time.Millisecond)

	// Unblock the single in-progress load: B must receive the runner without spawning a second server!
	close(sharedRelease)
	select {
	case runnerB := <-succB:
		require.NotNil(t, runnerB)
		require.Equal(t, int32(1), spawnCount.Load(), "in-flight load must survive head-waiter timeout when another live waiter wants the model")
	case err := <-errB:
		t.Fatalf("queued live waiter B unexpectedly failed: %v", err)
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for live waiter B to receive loaded runner")
	}

	cancelB()
	require.Eventually(t, func() bool {
		sShared.loadedMu.Lock()
		list := sShared.loaded[schedulerModelKey(m)]
		sShared.loadedMu.Unlock()
		if len(list) != 1 {
			return false
		}
		list[0].refMu.Lock()
		defer list[0].refMu.Unlock()
		return list[0].refCount == 0 && list[0].inFlightPending == 0
	}, 2*time.Second, 10*time.Millisecond, "runner refCount must return cleanly to 0 after waiter B finishes")
}

func TestLiveVMMQ8KV256PadSlabBoundaryOnGPU(t *testing.T) {
	buildLibDir, err := filepath.Abs(filepath.Join("..", "build", "lib", "ollama"))
	require.NoError(t, err)
	rocmDir := filepath.Join(buildLibDir, "rocm_v7_2")
	if _, err := os.Stat(filepath.Join(buildLibDir, "llama-server")); err != nil {
		t.Skip("compiled build/lib/ollama/llama-server not present")
	}
	if _, err := os.Stat(filepath.Join(rocmDir, "libggml-hip.so")); err != nil {
		t.Skip("compiled build/lib/ollama/rocm_v7_2/libggml-hip.so not present")
	}

	origWD, err := os.Getwd()
	require.NoError(t, err)
	repoRoot := filepath.Dir(filepath.Dir(filepath.Dir(buildLibDir)))
	require.NoError(t, os.Chdir(repoRoot))
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	origLibPath := ml.LibOllamaPath
	ml.LibOllamaPath = buildLibDir
	t.Cleanup(func() { ml.LibOllamaPath = origLibPath })

	t.Setenv("OLLAMA_LIBRARY_PATH", buildLibDir)
	t.Setenv("GGML_BACKEND_PATH", filepath.Join(rocmDir, "libggml-hip.so"))
	t.Setenv("LD_LIBRARY_PATH", strings.Join([]string{buildLibDir, rocmDir, "/opt/rocm/lib", "/opt/rocm/lib/rocm_sysdeps/lib"}, ":"))
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
	t.Setenv("OLLAMA_FLASH_ATTENTION", "true")
	t.Setenv("OLLAMA_NUM_PARALLEL", "2")

	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	s := InitScheduler(ctx)
	gpus := s.getGpuFn(ctx, nil)
	if len(gpus) == 0 {
		cancel()
		t.Skip("no live GPU discovered for VMM Q8_0 KV slab boundary test")
	}
	defer s.unloadAllRunners()
	defer cancel()
	s.Run(ctx)

	// n_embd=1024, n_head=4 -> head_dim=256, 1024 elements/row = 1,088 bytes/token in Q8_0 (matching Qwen3.8-27B).
	// Two 2 MiB slabs = 4,194,304 bytes = 3,855.06 tokens.
	// With ~3,848 distinct tokens active across 2 concurrent slots (1,924 each), used_max_p1*1088 = 4,186,624 <= 4 MiB,
	// while n_kv = GGML_PAD(3848, 256) = 4,096 tokens * 1,088 = 4,456,448 bytes (> 4 MiB into Slab #3)!
	pathQ8 := writeExecutableLlamaGGUFForServerTest(t, 2, 1024, 4, 1536, 16384)
	modelQ8 := &Model{Name: "live-q8-boundary:latest", ShortName: "live-q8-boundary:latest", ModelPath: pathQ8}
	keepAlive := &api.Duration{Duration: 2 * time.Minute}

	buildDistinctPrompt := func(seedOffset int, nToks int) string {
		var sb strings.Builder
		for i := 0; i < nToks; i++ {
			if i > 0 {
				sb.WriteByte(' ')
			}
			fmt.Fprintf(&sb, "t%d", ((seedOffset+i)%55)+4)
		}
		return sb.String()
	}
	// Distinct non-sharing prefixes so total allocated KV pages across Slot 0 + Slot 1 land right in [7681..7710] (4 * 2 MiB)!
	p0 := buildDistinctPrompt(0, 652)
	p1 := buildDistinctPrompt(29, 652)

	var wg sync.WaitGroup
	errs := make(chan error, 2)
	for idx, prompt := range []string{p0, p1} {
		wg.Add(1)
		go func(i int, pr string) {
			defer wg.Done()
			reqCtx, reqDone := context.WithCancel(ctx)
			defer reqDone()
			opts := api.DefaultOptions()
			opts.NumCtx = 16384
			opts.NumPredict = 12
			opts.Temperature = 0
			opts.Seed = 100 + i

			rCh, errCh := s.getRunner(reqCtx, modelQ8, opts, keepAlive, false, true, nil)
			select {
			case r := <-rCh:
				cErr := r.llama.Completion(reqCtx, llm.CompletionRequest{
					Prompt:  pr,
					Options: &opts,
				}, func(llm.CompletionResponse) {})
				if cErr != nil {
					errs <- cErr
				}
			case rErr := <-errCh:
				errs <- rErr
			}
		}(idx, prompt)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		require.NoError(t, e, "2-slot concurrent Q8_0 KV FlashAttention across 2 MiB VMM slab boundary must not page-fault")
	}
}


