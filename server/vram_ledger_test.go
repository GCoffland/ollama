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
	if gpus[0].FreeMemory < 2560*format.MebiByte {
		t.Skipf("skipping live GPU test while external workload leaves <2.5 GiB free (%s free)", format.HumanBytes2(gpus[0].FreeMemory))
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
	if gpus[0].FreeMemory < 2560*format.MebiByte {
		cancel()
		t.Skipf("skipping live GPU test while external workload leaves <2.5 GiB free (%s free)", format.HumanBytes2(gpus[0].FreeMemory))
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

func writeTypedLlamaGGUFForServerTest(t *testing.T, weightType gguf.TensorType, nLayer, nEmbd, nHead, nHeadKV, nFF, nCtxTrain int) string {
	t.Helper()
	qTensor := func(name string, tt gguf.TensorType, dims ...uint64) *gguftest.Tensor {
		elems := uint64(1)
		shape := make([]uint64, len(dims))
		for i, d := range dims {
			shape[i] = d
			elems *= d
		}
		var nbytes uint64
		switch tt {
		case gguf.TensorTypeQ8_0:
			nbytes = (elems / 32) * 34
		case gguf.TensorTypeF16, gguf.TensorTypeBF16:
			nbytes = elems * 2
		default:
			nbytes = elems * 4
		}
		return &gguftest.Tensor{
			Name:     name,
			Type:     tt,
			Shape:    shape,
			WriterTo: strings.NewReader(string(make([]byte, nbytes))),
		}
	}
	tensors := []*gguftest.Tensor{
		qTensor("token_embd.weight", gguf.TensorTypeF16, uint64(nEmbd), 256),
		qTensor("output_norm.weight", gguf.TensorTypeF32, uint64(nEmbd)),
		qTensor("output.weight", weightType, uint64(nEmbd), 256),
	}
	kvDim := uint64((nEmbd / nHead) * nHeadKV)
	for l := range nLayer {
		pfx := fmt.Sprintf("blk.%d.", l)
		tensors = append(tensors,
			qTensor(pfx+"attn_norm.weight", gguf.TensorTypeF32, uint64(nEmbd)),
			qTensor(pfx+"attn_q.weight", weightType, uint64(nEmbd), uint64(nEmbd)),
			qTensor(pfx+"attn_k.weight", weightType, uint64(nEmbd), kvDim),
			qTensor(pfx+"attn_v.weight", weightType, uint64(nEmbd), kvDim),
			qTensor(pfx+"attn_output.weight", weightType, uint64(nEmbd), uint64(nEmbd)),
			qTensor(pfx+"ffn_norm.weight", gguf.TensorTypeF32, uint64(nEmbd)),
			qTensor(pfx+"ffn_gate.weight", weightType, uint64(nEmbd), uint64(nFF)),
			qTensor(pfx+"ffn_up.weight", weightType, uint64(nEmbd), uint64(nFF)),
			qTensor(pfx+"ffn_down.weight", weightType, uint64(nFF), uint64(nEmbd)),
		)
	}
	path, _ := createBinFile(t, gguftest.KV{
		"general.architecture":                   "llama",
		"llama.context_length":                   uint32(nCtxTrain),
		"llama.embedding_length":                 uint32(nEmbd),
		"llama.feed_forward_length":              uint32(nFF),
		"llama.block_count":                      uint32(nLayer),
		"llama.attention.head_count":             uint32(nHead),
		"llama.attention.head_count_kv":          uint32(nHeadKV),
		"llama.attention.layer_norm_rms_epsilon": float32(1e-5),
		"tokenizer.ggml.model":                   "llama",
		"tokenizer.ggml.tokens":                  []string{"<unk>", "<s>", "</s>"},
		"tokenizer.ggml.scores":                  []float32{0, 0, 0},
		"tokenizer.ggml.token_type":              []int32{2, 3, 3},
	}, tensors)
	return path
}

func TestDynamicRuntimeDefaultsAndPlacementV26(t *testing.T) {
	// 1. ROCm MinimumMemory() == 192 MiB while CUDA (457 MiB) and Metal (512 MiB) stay untouched.
	rocmDev := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, TotalMemory: 32 * format.GibiByte, FreeMemory: 32 * format.GibiByte}
	cudaDev := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, TotalMemory: 24 * format.GibiByte, FreeMemory: 24 * format.GibiByte}
	metalDev := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "Metal"}, TotalMemory: 32 * format.GibiByte, FreeMemory: 32 * format.GibiByte}
	require.Equal(t, uint64(192*format.MebiByte), rocmDev.MinimumMemory(), "ROCm MinimumMemory must match measured 192 MiB context")
	require.Equal(t, uint64(457*format.MebiByte), cudaDev.MinimumMemory(), "CUDA MinimumMemory must remain 457 MiB")
	require.Equal(t, uint64(512*format.MebiByte), metalDev.MinimumMemory(), "Metal MinimumMemory must remain 512 MiB")

	// 2. Model-precision-matched automatic KV cache type when OLLAMA_KV_CACHE_TYPE is unset,
	// including head-dimension compatibility checks (head_dim=64 -> q8_0; head_dim=80 or 32 -> f16 fallback!).
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "")
	f16Path := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeF16, 2, 256, 4, 4, 512, 131072)
	q8Path := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 2, 256, 4, 4, 512, 131072)         // head_dim = 64
	q8Phi80Path := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 2, 320, 4, 4, 512, 16384)     // head_dim = 80 (not % 32)
	q8Tiny32Path := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 2, 128, 4, 4, 256, 16384)    // head_dim = 32 (unsupported GPU FA)
	f16Model, err := llm.LoadModel(f16Path, 1024)
	require.NoError(t, err)
	q8Model, err := llm.LoadModel(q8Path, 1024)
	require.NoError(t, err)
	q8Phi80Model, err := llm.LoadModel(q8Phi80Path, 1024)
	require.NoError(t, err)
	q8Tiny32Model, err := llm.LoadModel(q8Tiny32Path, 1024)
	require.NoError(t, err)

	require.Equal(t, "f16", llm.EffectiveKVCacheType(f16Model, ml.FlashAttentionEnabled), "16-bit model must preserve f16 KV precision")
	require.Equal(t, "q8_0", llm.EffectiveKVCacheType(q8Model, ml.FlashAttentionEnabled), "<=8-bit quantized model with head_dim=64 must auto-select q8_0 KV with FA")
	require.Equal(t, "f16", llm.EffectiveKVCacheType(q8Phi80Model, ml.FlashAttentionEnabled), "head_dim=80 (non-multiple-of-32) must fall back to f16 KV")
	require.Equal(t, "f16", llm.EffectiveKVCacheType(q8Tiny32Model, ml.FlashAttentionEnabled), "head_dim=32 (unsupported GPU FA dim) must fall back to f16 KV")
	require.Equal(t, "f16", llm.EffectiveKVCacheType(q8Model, ml.FlashAttentionDisabled), "non-FA fallback must use f16 KV")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "q4_0")
	require.Equal(t, "q4_0", llm.EffectiveKVCacheType(f16Model, ml.FlashAttentionEnabled), "explicit OLLAMA_KV_CACHE_TYPE override must win")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "")

	// 3. Zero-config dynamic VMM n_ctx (up to n_ctx_train without 32K tier cap), uncapped virtual slots (up to 256),
	// and co-resident boot-VRAM fit without shrinking virtual n_ctx when another model occupies 1.5 GiB!
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "")
	t.Setenv("OLLAMA_NUM_PARALLEL", "")
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "")
	t.Setenv("OLLAMA_GPU_ONLY", "true")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := InitScheduler(ctx)
	sysInfo := ml.SystemInfo{TotalMemory: 128 * format.GibiByte, FreeMemory: 96 * format.GibiByte}

	var capturedNumParallel int
	var capturedConfig llm.LlamaServerConfig
	s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, modelPath string, _ *gguf.Model, _, _ []string, _ api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		capturedNumParallel = numParallel
		capturedConfig = config
		return &mockLlm{modelPath: modelPath, vramSize: 2 * format.GibiByte, totalSize: 2 * format.GibiByte, contextLength: config.KVPoolTokens}, nil
	}

	mSmallQ8 := &Model{
		Name:      "q8-128k:latest",
		ShortName: "q8-128k:latest",
		ModelPath: q8Path,
	}
	optsAuto := api.DefaultOptions()
	optsAuto.NumCtx = 32768 // Simulates legacy routes.go 32K tier default on 32 GiB GPU
	reqAuto := &LlmRequest{
		ctx:          ctx,
		model:        mSmallQ8,
		opts:         optsAuto,
		numCtxAuto:   true,
		numBatchAuto: true,
		successCh:    make(chan *runnerRef, 1),
		errCh:        make(chan error, 1),
	}
	needEvict := s.load(reqAuto, sysInfo, []ml.DeviceInfo{rocmDev}, true)
	require.False(t, needEvict)
	require.Equal(t, 131072, capturedConfig.KVPoolTokens, "VMM auto context must expand up to n_ctx_train (131072) without 32K/64K cap")
	require.Equal(t, 256, capturedNumParallel, "VMM pure-attention auto parallel slots must scale up to 256 (LLAMA_MAX_SEQ)")

	// 4. Multi-GPU Decision Tree 2: small model (< X) picks single freest GPU; heavy model (>= X) picks TP across GPUs;
	// manual OLLAMA_TENSOR_SPLIT="2,1" falls back to proportional layer split when 4 KV heads don't divide 2:1,
	// while OLLAMA_TENSOR_SPLIT="3,1" uses TP!
	gpuA := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, Name: "ROCm0", TotalMemory: 32 * format.GibiByte, FreeMemory: 18 * format.GibiByte}
	gpuB := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "1", Library: "ROCm"}, Name: "ROCm1", TotalMemory: 32 * format.GibiByte, FreeMemory: 31 * format.GibiByte}

	selSmall, optsSmall := s.selectDynamicModelPlacement(sysInfo, []ml.DeviceInfo{gpuA, gpuB}, q8Model, 512*format.MebiByte, 1*format.GibiByte, api.DefaultOptions(), true)
	require.Len(t, gpusForPlacement(selSmall, optsSmall), 1, "small model (< X) must stay on 1 GPU to avoid PCIe sync & extra ROCm context")
	require.Equal(t, "1", gpusForPlacement(selSmall, optsSmall)[0].ID, "small model must land on the GPU with highest free VRAM")

	heavyPath := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 2, 128, 16, 4, 256, 65536)
	require.NoError(t, os.Truncate(heavyPath, int64(20*format.GibiByte)))
	heavyGGUF, err := llm.LoadModel(heavyPath, 1024)
	require.NoError(t, err)
	selHeavy, optsHeavy := s.selectDynamicModelPlacement(sysInfo, []ml.DeviceInfo{gpuA, gpuB}, heavyGGUF, 20*format.GibiByte, 22*format.GibiByte, api.DefaultOptions(), true)
	require.Len(t, gpusForPlacement(selHeavy, optsHeavy), 2, "heavy model (>= X) must distribute across GPUs")

	mode21 := llm.ResolveMultiGPUSplitModeWithWeights("auto", "llama", false, heavyGGUF, []ml.DeviceInfo{gpuA, gpuB}, []float64{2, 1}, false, true)
	require.Equal(t, "layer", mode21, "4 KV heads cannot divide 2:1 -> must fall back cleanly to proportional layer split")
	mode31 := llm.ResolveMultiGPUSplitModeWithWeights("auto", "llama", false, heavyGGUF, []ml.DeviceInfo{gpuA, gpuB}, []float64{3, 1}, false, true)
	require.Equal(t, "tp", mode31, "4 KV heads divide 3:1 (3 heads + 1 head) -> must use asymmetric Tensor Parallelism")

	// 5. Mid-inference low-VRAM pressure broker: trims/parks idle co-resident donor when active VMM runner is running low on free HBM2.
	sPress := InitScheduler(ctx)
	donorLlm := &mockVirtualLlm{
		mockLlm: mockLlm{vramSize: 1536 * format.MebiByte, totalSize: 1536 * format.MebiByte, vramByGPU: map[ml.DeviceID]uint64{rocmDev.DeviceID: 1536 * format.MebiByte}},
		status: llm.VRAMStatus{
			VMMSupported:        true,
			WeightsVMM:          true,
			WeightsVirtualBytes: 1200 * format.MebiByte,
			WeightsMappedBytes:  1200 * format.MebiByte,
			KVVMM:               true,
			KVVirtualBytes:      256 * format.MebiByte,
			KVMappedBytes:       256 * format.MebiByte,
			KVPinnedBytes:       0,
			KVReclaimableBytes:  128 * format.MebiByte,
		},
	}
	donorRef := &runnerRef{
		modelKey:          "idle-embed",
		modelPath:         "idle-embed",
		llama:             donorLlm,
		gpus:              []ml.DeviceID{rocmDev.DeviceID},
		vramSize:          1536 * format.MebiByte,
		totalSize:         1536 * format.MebiByte,
		vramLiveTelemetry: true,
	}
	activeVirt := &mockVirtualLlm{
		mockLlm: mockLlm{vramSize: 30 * format.GibiByte, totalSize: 30 * format.GibiByte, vramByGPU: map[ml.DeviceID]uint64{rocmDev.DeviceID: 30 * format.GibiByte}},
		status: llm.VRAMStatus{
			VMMSupported:       true,
			KVVMM:              true,
			KVVirtualBytes:     1024 * format.MebiByte,
			KVMappedBytes:      512 * format.MebiByte,
			KVReclaimableBytes: 256 * format.MebiByte,
		},
	}
	activeRef := &runnerRef{
		modelKey:          "active-27b",
		modelPath:         "active-27b",
		llama:             activeVirt,
		gpus:              []ml.DeviceID{rocmDev.DeviceID},
		refCount:          1,
		vramLiveTelemetry: true,
	}
	otherCardDonor := &mockVirtualLlm{
		mockLlm: mockLlm{vramSize: 2 * format.GibiByte, totalSize: 2 * format.GibiByte, vramByGPU: map[ml.DeviceID]uint64{gpuB.DeviceID: 2 * format.GibiByte}},
		status: llm.VRAMStatus{
			VMMSupported:        true,
			WeightsVMM:          true,
			WeightsVirtualBytes: 1800 * format.MebiByte,
			WeightsMappedBytes:  1800 * format.MebiByte,
			KVVMM:               true,
			KVVirtualBytes:      200 * format.MebiByte,
			KVMappedBytes:       200 * format.MebiByte,
			KVReclaimableBytes:  160 * format.MebiByte,
		},
	}
	otherCardRef := &runnerRef{
		modelKey:          "idle-other-gpu",
		modelPath:         "idle-other-gpu",
		llama:             otherCardDonor,
		gpus:              []ml.DeviceID{gpuB.DeviceID},
		vramSize:          2 * format.GibiByte,
		totalSize:         2 * format.GibiByte,
		vramLiveTelemetry: true,
		expiresAt:         time.Now().Add(-time.Minute), // Earlier expiration, but on unpressured GPU 1!
	}
	sPress.loadedMu.Lock()
	sPress.addLoadedRunnerLocked(otherCardRef)
	sPress.addLoadedRunnerLocked(donorRef)
	sPress.addLoadedRunnerLocked(activeRef)
	sPress.loadedMu.Unlock()

	lowFreeGPU := rocmDev
	lowFreeGPU.FreeMemory = 180 * format.MebiByte // < 384 MiB active pressure watermark on GPU 0
	reclaimed := sPress.reclaimForActiveVRAMHeadroom(ctx, []ml.DeviceInfo{lowFreeGPU, gpuB})
	require.GreaterOrEqual(t, reclaimed, uint64(256*format.MebiByte), "mid-inference low-VRAM broker must trim/park idle co-resident donor on pressured GPU")
	require.Equal(t, uint64(256*format.MebiByte), activeVirt.status.KVReclaimableBytes, "mid-inference low-VRAM broker must NOT trim active runner's warm Radix KV cache")
	require.Equal(t, uint64(0), otherCardDonor.status.WeightsParkedBytes, "idle donor on unpressured GPU 1 must remain untouched")
	require.Equal(t, uint64(160*format.MebiByte), otherCardDonor.status.KVReclaimableBytes, "idle donor KV on unpressured GPU 1 must remain untouched")

	// 6. FlashAttentionDisabled KV prediction accuracy: when OLLAMA_KV_CACHE_TYPE is unset and FA is disabled,
	// PredictServerVRAMForParallelWithFA must size f16 KV (~2x larger than q8_0 FA KV).
	predFAOn := llm.PredictServerVRAMForParallelWithFA(q8Path, q8Model, 32768, 1, ml.FlashAttentionEnabled)
	predFAOff := llm.PredictServerVRAMForParallelWithFA(q8Path, q8Model, 32768, 1, ml.FlashAttentionDisabled)
	require.Greater(t, predFAOff, predFAOn, "FA-disabled VRAM prediction must account for f16 KV fallback")

	// 7. Multi-GPU single-card crossover under huge n_ctx_train (1M tokens): a <X (4 GiB) model must stay on 1 GPU
	// rather than widening across all GPUs due to uncapped n_ctx_train KV before fitToCap runs!
	// Use compact 128-dim tensor payloads + sparse 4 GiB file size + 1M context_length (1M * ~100 KiB/tok = ~100 GiB full 1M KV > 32 GiB card!).
	longTrainPath := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 12, 256, 4, 4, 512, 1048576)
	require.NoError(t, os.Truncate(longTrainPath, int64(4*format.GibiByte)))
	mLongSmall := &Model{Name: "small-1m:latest", ShortName: "small-1m:latest", ModelPath: longTrainPath}
	var assignedSingleCount int
	var assignedSinglePool int
	sMulti := InitScheduler(ctx)
	sMulti.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		assignedSingleCount = len(assigned)
		assignedSinglePool = config.KVPoolTokens
		return &mockLlm{modelPath: modelPath, vramSize: 6 * format.GibiByte, totalSize: 6 * format.GibiByte, contextLength: config.KVPoolTokens}, nil
	}
	optsLong := api.DefaultOptions()
	optsLong.NumCtx = 32768
	reqLong := &LlmRequest{
		ctx:          ctx,
		model:        mLongSmall,
		opts:         optsLong,
		numCtxAuto:   true,
		numBatchAuto: true,
		successCh:    make(chan *runnerRef, 1),
		errCh:        make(chan error, 1),
	}
	require.False(t, sMulti.load(reqLong, sysInfo, []ml.DeviceInfo{gpuA, gpuB}, false))
	require.Equal(t, 1, assignedSingleCount, "small <X model with 1M n_ctx_train must stay on 1 GPU and right-size context to that GPU")
	require.Greater(t, assignedSinglePool, 32768)

	// 8. Two-pass co-resident VMM reclamation: Pass 1 parks an idle VMM donor, and Pass 2 (vmmReclaimAttempted=true)
	// loads the incoming 29 GiB VMM model alongside the parked donor WITHOUT Tier-4 evicting the donor or shrinking virtual n_ctx!
	sCo := InitScheduler(ctx)
	sCo.waitForRecovery = 5 * time.Millisecond
	donor2Path := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 2, 256, 4, 4, 512, 8192)
	require.NoError(t, os.Truncate(donor2Path, int64(3200*format.MebiByte)))
	mDonor2 := &Model{Name: "vmm-donor:latest", ShortName: "vmm-donor:latest", ModelPath: donor2Path}

	big29Path := writeTypedLlamaGGUFForServerTest(t, gguf.TensorTypeQ8_0, 4, 256, 4, 4, 512, 131072)
	require.NoError(t, os.Truncate(big29Path, int64(29*format.GibiByte)))
	mBig29 := &Model{Name: "vmm-29g:latest", ShortName: "vmm-29g:latest", ModelPath: big29Path}

	sCo.getSystemInfoFn = func() ml.SystemInfo { return sysInfo }
	sCo.getGpuFn = func(_ context.Context, _ []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{rocmDev}
	}
	var gotBig29Pool int
	var donorVirt *mockVirtualLlm
	sCo.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _, _ []string, _ api.Options, _ int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		devID := assigned[0].DeviceID
		if modelPath == donor2Path {
			donorVirt = &mockVirtualLlm{
				mockLlm: mockLlm{modelPath: modelPath, vramSize: 3400 * format.MebiByte, totalSize: 3400 * format.MebiByte, vramByGPU: map[ml.DeviceID]uint64{devID: 3400 * format.MebiByte}, contextLength: config.KVPoolTokens},
				status: llm.VRAMStatus{
					VMMSupported:        true,
					WeightsVMM:          true,
					WeightsVirtualBytes: 3100 * format.MebiByte,
					WeightsMappedBytes:  3100 * format.MebiByte,
					KVVMM:               true,
					KVVirtualBytes:      300 * format.MebiByte,
					KVMappedBytes:       300 * format.MebiByte,
					KVReclaimableBytes:  256 * format.MebiByte,
				},
			}
			return donorVirt, nil
		}
		gotBig29Pool = config.KVPoolTokens
		return &mockVirtualLlm{
			mockLlm: mockLlm{modelPath: modelPath, vramSize: 29200 * format.MebiByte, totalSize: 29200 * format.MebiByte, vramByGPU: map[ml.DeviceID]uint64{devID: 29200 * format.MebiByte}, contextLength: config.KVPoolTokens},
			status:  llm.VRAMStatus{VMMSupported: true, WeightsVMM: true, KVVMM: true},
		}, nil
	}
	sCo.Run(ctx)
	keepCo := &api.Duration{Duration: 2 * time.Minute}
	cD, doneD := context.WithCancel(ctx)
	rChD, errChD := sCo.getRunner(cD, mDonor2, api.DefaultOptions(), keepCo, true, true, nil)
	select {
	case <-rChD:
	case e := <-errChD:
		require.NoError(t, e)
	}
	doneD()
	require.Eventually(t, func() bool {
		sCo.loadedMu.Lock()
		defer sCo.loadedMu.Unlock()
		for _, r := range sCo.allLoadedRunnersLocked() {
			r.refMu.Lock()
			idle := r.isIdleLocked()
			r.refMu.Unlock()
			return idle
		}
		return false
	}, 2*time.Second, 10*time.Millisecond)

	cB, doneB := context.WithCancel(ctx)
	defer doneB()
	optsB := api.DefaultOptions()
	optsB.NumCtx = 32768
	rChB, errChB := sCo.getRunner(cB, mBig29, optsB, keepCo, true, true, nil)
	select {
	case <-rChB:
	case e := <-errChB:
		require.NoError(t, e)
	}
	require.Equal(t, 1, sCo.LoadedReplicaCount(schedulerModelKey(mDonor2)), "Pass 2 after VMM weight parking must NOT Tier-4 evict the parked donor")
	require.Greater(t, donorVirt.status.WeightsParkedBytes, uint64(0), "Pass 1 must have actually parked VMM donor tail weight slabs")
	require.Equal(t, 131072, gotBig29Pool, "Pass 2 VMM co-resident load must preserve full placeTotal-bounded virtual n_ctx")
}

func TestLiveDynamicZeroConfigAndVMML2RestoreOnGPU(t *testing.T) {
	buildLibDir, err := filepath.Abs("../build/lib/ollama")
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

	l2Dir := t.TempDir()
	t.Setenv("OLLAMA_LIBRARY_PATH", buildLibDir)
	t.Setenv("GGML_BACKEND_PATH", filepath.Join(rocmDir, "libggml-hip.so"))
	t.Setenv("LD_LIBRARY_PATH", strings.Join([]string{buildLibDir, rocmDir, "/opt/rocm/lib", "/opt/rocm/lib/rocm_sysdeps/lib"}, ":"))
	// Leave capacity knobs UNSET to verify zero-config dynamic defaults on live MI100!
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "")
	t.Setenv("OLLAMA_NUM_PARALLEL", "")
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "")
	t.Setenv("OLLAMA_FLASH_ATTENTION", "true")
	t.Setenv("OLLAMA_GPU_ONLY", "true")
	t.Setenv("OLLAMA_HOST_KV_CACHE_GB", "1")
	t.Setenv("OLLAMA_HOST_KV_CACHE_DIR", l2Dir)

	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	s := InitScheduler(ctx)
	gpus := s.getGpuFn(ctx, nil)
	if len(gpus) == 0 {
		cancel()
		t.Skip("no live GPU discovered for zero-config VMM test")
	}
	if gpus[0].FreeMemory < 2560*format.MebiByte {
		cancel()
		t.Skipf("skipping live GPU test while external workload leaves <2.5 GiB free (%s free)", format.HumanBytes2(gpus[0].FreeMemory))
	}
	defer s.unloadAllRunners()
	defer cancel()
	s.Run(ctx)

	path128k := writeExecutableLlamaGGUFForServerTest(t, 2, 1024, 4, 1536, 131072)
	model128k := &Model{Name: "live-zeroconf-128k:latest", ShortName: "live-zeroconf-128k:latest", ModelPath: path128k}
	keepAlive := &api.Duration{Duration: 2 * time.Minute}

	var longPrefix strings.Builder
	for i := range 900 {
		if i > 0 {
			longPrefix.WriteByte(' ')
		}
		fmt.Fprintf(&longPrefix, "t%d", (i%55)+4)
	}
	prefixStr := longPrefix.String() // ~2,700 tokens (> 2,048 initial VMM mapped slab!)

	// Turn 1: auto-NumCtx request (simulating routes.go automatic 32K default with numCtxAuto=true)
	reqCtx1, done1 := context.WithCancel(ctx)
	opts1 := api.DefaultOptions()
	opts1.NumCtx = 32768
	opts1.NumPredict = 4
	opts1.Temperature = 0
	opts1.Seed = 42
	rCh1, errCh1 := s.getRunner(reqCtx1, model128k, opts1, keepAlive, true, true, nil)
	var runner *runnerRef
	select {
	case runner = <-rCh1:
		require.NotNil(t, runner)
	case rErr := <-errCh1:
		done1()
		require.NoError(t, rErr)
	}
	require.Equal(t, 131072, runner.llama.ContextLength(), "live MI100 runner must auto-expand virtual n_ctx to n_ctx_train (131072)")
	require.Equal(t, 256, runner.numParallel, "live MI100 pure-attention runner must auto-scale virtual slots to 256")

	virt, ok := runner.llama.(llm.VRAMVirtualizer)
	require.True(t, ok)
	stBoot, okSt := virt.FetchVRAMStatus(ctx)
	require.True(t, okSt)
	require.True(t, stBoot.KVVMM, "HIP VMM demand-paged KV must be active on MI100")
	require.Less(t, stBoot.KVMappedBytes*4, stBoot.KVVirtualBytes, "only initial 2048-token slab must be mapped at boot out of 131072 virtual tokens")

	err = runner.llama.Completion(reqCtx1, llm.CompletionRequest{
		Prompt:  prefixStr + " t10",
		Options: &opts1,
	}, func(llm.CompletionResponse) {})
	require.NoError(t, err)
	done1()

	// Wait for runner to become idle, then run a completely different short prompt on all warm state + trim VMM KV
	// so the >2048-token prefix is evicted from GPU Radix and must be DMA-restored from Host-RAM L2 into unmapped VMM slabs!
	require.Eventually(t, func() bool {
		runner.refMu.Lock()
		defer runner.refMu.Unlock()
		return runner.isIdleLocked()
	}, 5*time.Second, 20*time.Millisecond)

	_, err = virt.TrimVRAM(ctx, llm.VRAMTrimRequest{KV: true, RS: true})
	require.NoError(t, err)

	reqCtx2, done2 := context.WithCancel(ctx)
	defer done2()
	opts2 := opts1
	rCh2, errCh2 := s.getRunner(reqCtx2, model128k, opts2, keepAlive, true, true, nil)
	select {
	case r2 := <-rCh2:
		require.Same(t, runner, r2, "follow-up auto-ctx request must reuse 128K VMM runner without reload")
	case rErr := <-errCh2:
		require.NoError(t, rErr)
	}
	err = runner.llama.Completion(reqCtx2, llm.CompletionRequest{
		Prompt:  prefixStr + " t11",
		Options: &opts2,
	}, func(llm.CompletionResponse) {})
	require.NoError(t, err, "Host-RAM L2 restore above 2048 VMM tokens must demand-map slabs cleanly without page fault")
	done2()

	// Also verify explicit small NumBatch (< 256, e.g. 64) with auto-parallel slots on live MI100
	// clamps n_parallel <= NumBatch and never triggers GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max).
	pathSmallBatch := writeExecutableLlamaGGUFForServerTest(t, 2, 1024, 4, 1536, 8192)
	modelSmallBatch := &Model{Name: "live-smallbatch64:latest", ShortName: "live-smallbatch64:latest", ModelPath: pathSmallBatch}
	reqCtx3, done3 := context.WithCancel(ctx)
	defer done3()
	opts3 := api.DefaultOptions()
	opts3.NumCtx = 4096
	opts3.NumBatch = 64
	opts3.NumPredict = 4
	opts3.Temperature = 0
	rCh3, errCh3 := s.getRunner(reqCtx3, modelSmallBatch, opts3, keepAlive, false, false, nil)
	select {
	case r3 := <-rCh3:
		require.LessOrEqual(t, r3.numParallel, 64, "auto-parallel slots must not exceed explicit NumBatch=64")
		cErr := r3.llama.Completion(reqCtx3, llm.CompletionRequest{
			Prompt:  "t4 t5 t6 t7",
			Options: &opts3,
		}, func(llm.CompletionResponse) {})
		require.NoError(t, cErr)
	case rErr := <-errCh3:
		require.NoError(t, rErr)
	}
}


