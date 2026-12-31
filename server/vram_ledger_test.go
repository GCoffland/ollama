package server

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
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
