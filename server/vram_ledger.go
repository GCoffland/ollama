package server

import (
	"cmp"
	"context"
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

const (
	defaultAgingDeadline          = 20 * time.Second
	defaultResidencyHoldMult      = 4
	minResidencyHoldFloor         = 200 * time.Millisecond
	l2RestoreCrossoverTokens      = 128
	assumedPrefillTokensPerMS     = 0.65 // ~650 tok/s prefill baseline
	defaultKVBytesPerToken        = 32768
	defaultPCIeBytesPerMS         = 4 * 1024 * 1024 // ~4 GiB/s conservative initial estimate until measured live
	assumedL2SetupOverheadMS      = 15.0
)

// AgingDeadline returns the bounded starvation-prevention deadline after which
// a waiting request for an unloaded or parked model promotes ahead of resident work.
func (s *Scheduler) AgingDeadline() time.Duration {
	s.cfgMu.RLock()
	override := s.agingDeadlineOverride
	s.cfgMu.RUnlock()
	if override != nil && *override > 0 {
		return *override
	}
	if raw := strings.TrimSpace(os.Getenv("OLLAMA_SCHED_AGING_MS")); raw != "" {
		if ms, err := strconv.Atoi(raw); err == nil && ms > 0 {
			return time.Duration(ms) * time.Millisecond
		}
	}
	return defaultAgingDeadline
}

// estimatePrefixRecomputeMS estimates GPU compute time (ms) required to recompute
// nTokens of prompt prefix from scratch.
func estimatePrefixRecomputeMS(nTokens int) float64 {
	if nTokens <= 0 {
		return 0
	}
	return float64(nTokens) / assumedPrefillTokensPerMS
}

// estimatePrefixRestoreOrRecomputeMS evaluates the transfer-vs-recompute cost model:
// below l2RestoreCrossoverTokens (~128 tokens), recomputing directly on the target GPU
// avoids DMA setup overhead; above 128 tokens, pulling committed blocks from Host-RAM L2
// over PCIe is ~10x-100x faster than full transformer/recurrent prefill recomputation.
func estimatePrefixRestoreOrRecomputeMS(nTokens int, hasHostL2 bool) float64 {
	return estimatePrefixRestoreOrRecomputeMSWithRates(nTokens, hasHostL2, defaultKVBytesPerToken, defaultPCIeBytesPerMS)
}

func estimatePrefixRestoreOrRecomputeMSWithRates(nTokens int, hasHostL2 bool, kvBytesPerTok uint64, pcieBytesPerMS float64) float64 {
	recomp := estimatePrefixRecomputeMS(nTokens)
	if !hasHostL2 || nTokens < l2RestoreCrossoverTokens {
		return recomp
	}
	if kvBytesPerTok == 0 {
		kvBytesPerTok = defaultKVBytesPerToken
	}
	if pcieBytesPerMS <= 0 {
		pcieBytesPerMS = defaultPCIeBytesPerMS
	}
	dmaBytes := float64(uint64(nTokens) * kvBytesPerTok)
	dmaMS := assumedL2SetupOverheadMS + (dmaBytes / pcieBytesPerMS)
	return min(recomp, dmaMS)
}

func (runner *runnerRef) effectiveKVBytesPerTokenLocked() uint64 {
	if runner.vramLiveTelemetry && runner.vramStatus.KVVirtualBytes > 0 {
		totalToks := runner.kvTotalTokens
		if totalToks <= 0 && runner.vramStatus.NCtx > 0 {
			totalToks = runner.vramStatus.NCtx
		}
		if totalToks <= 0 {
			totalToks = runner.totalKVTokensLocked()
		}
		if totalToks > 0 {
			if bpt := runner.vramStatus.KVVirtualBytes / uint64(totalToks); bpt > 0 {
				return bpt
			}
		}
	}
	return defaultKVBytesPerToken
}

func (runner *runnerRef) effectivePCIeBytesPerMSLocked() float64 {
	if runner.measuredPCIeBytesPerMS > 0 {
		return runner.measuredPCIeBytesPerMS
	}
	return defaultPCIeBytesPerMS
}

func (runner *runnerRef) refreshVRAMTelemetry(ctx context.Context) {
	if runner == nil {
		return
	}
	runner.refMu.Lock()
	srv := runner.llama
	loading := runner.loading
	unloaded := runner.unloaded
	runner.refMu.Unlock()
	if loading || unloaded || srv == nil {
		return
	}
	virt, ok := srv.(llm.VRAMVirtualizer)
	if !ok {
		return
	}
	st, ok := virt.FetchVRAMStatus(ctx)
	if !ok {
		return
	}
	runner.refMu.Lock()
	if !runner.unloaded {
		runner.applyVRAMStatusLocked(st)
	}
	runner.refMu.Unlock()
}

func (runner *runnerRef) tryRefreshVRAMTelemetry(ctx context.Context) {
	if runner == nil || !runner.refMu.TryLock() {
		return
	}
	srv := runner.llama
	loading := runner.loading
	unloaded := runner.unloaded
	runner.refMu.Unlock()
	if loading || unloaded || srv == nil {
		return
	}
	virt, ok := srv.(llm.VRAMVirtualizer)
	if !ok {
		return
	}
	st, ok := virt.FetchVRAMStatus(ctx)
	if !ok || !runner.refMu.TryLock() {
		return
	}
	if !runner.unloaded {
		runner.applyVRAMStatusLocked(st)
	}
	runner.refMu.Unlock()
}

func (s *Scheduler) refreshAllVRAMTelemetry(ctx context.Context) {
	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()
	if len(runners) == 0 {
		return
	}
	pollCtx, cancel := context.WithTimeout(ctx, 250*time.Millisecond)
	defer cancel()
	for _, r := range runners {
		r.refreshVRAMTelemetry(pollCtx)
	}
}

func (s *Scheduler) hasReclaimableVRAMLocked() bool {
	for _, list := range s.loaded {
		for _, r := range list {
			if r.refMu.TryLock() {
				reclaim := !r.unloaded && (r.vramReclaimableBytes > 0 || (r.isIdleLocked() && r.vramStatus.WeightsVMM && r.vramStatus.WeightsMappedBytes > 0))
				r.refMu.Unlock()
				if reclaim {
					return true
				}
			}
		}
	}
	return false
}

func (runner *runnerRef) applyVRAMStatusLocked(st llm.VRAMStatus) {
	runner.vramLiveTelemetry = true
	runner.vramStatus = st
	runner.weightsParkedBytes = st.WeightsParkedBytes

	var unmapped uint64
	if st.KVVMM && st.KVVirtualBytes > st.KVMappedBytes {
		unmapped += st.KVVirtualBytes - st.KVMappedBytes
	}
	if st.RSVirtualBytes > st.RSMappedBytes {
		unmapped += st.RSVirtualBytes - st.RSMappedBytes
	}
	if st.WeightsVMM && st.WeightsParkedBytes > 0 {
		unmapped += st.WeightsParkedBytes
	}
	runner.vramUnmappedDelta = unmapped

	var reclaimable uint64
	reclaimable += st.KVReclaimableBytes + st.RSReclaimableBytes
	if st.MMProjResident && st.MMProjLazy && st.MMProjInflight == 0 {
		reclaimable += st.MMProjEstimatedBytes
	}
	runner.vramReclaimableBytes = reclaimable
}

func (runner *runnerRef) effectiveMappedVRAMLocked(rawVRAM uint64) uint64 {
	if !runner.vramLiveTelemetry || runner.vramUnmappedDelta == 0 {
		return rawVRAM
	}
	if runner.vramUnmappedDelta >= rawVRAM {
		return 0
	}
	return rawVRAM - runner.vramUnmappedDelta
}

func (runner *runnerRef) effectiveMappedVRAMForGPULocked(devID ml.DeviceID, rawGPUVRAM uint64) uint64 {
	if !runner.vramLiveTelemetry || runner.vramUnmappedDelta == 0 || len(runner.gpus) == 0 {
		return rawGPUVRAM
	}
	perGPUShare := runner.vramUnmappedDelta / uint64(len(runner.gpus))
	if perGPUShare >= rawGPUVRAM {
		return 0
	}
	return rawGPUVRAM - perGPUShare
}

// recordWakeLatency updates the runner's anti-thrash minimum residency quantum
// T_hold = min(AgingDeadline/2, max(minResidencyHoldFloor, 4 * T_wake)).
func (s *Scheduler) recordWakeLatency(runner *runnerRef, wakeDur time.Duration) {
	if runner == nil || wakeDur <= 0 {
		return
	}
	hold := max(minResidencyHoldFloor, time.Duration(defaultResidencyHoldMult)*wakeDur)
	maxHold := s.AgingDeadline() / 2
	if maxHold > 0 && hold > maxHold {
		hold = maxHold
	}
	runner.refMu.Lock()
	runner.lastWakeDuration = wakeDur
	runner.residencyHoldUntil = time.Now().Add(hold)
	runner.refMu.Unlock()
}

// reclaimVRAMForLoad executes the Global 5-Tier GPU Page Table reclamation protocol
// before the scheduler ever resorts to Tier-4 full subprocess termination:
//   - Tier 0 (Pinned Active Execution, activeLoad > 0): weights & active KV slabs are NEVER parked/evicted.
//   - Tier 1 (Unpinned Radix KV Slabs): trimmed via POST /internal/vram/trim (0 B PCIe write).
//   - Tier 2 (Idle Auxiliaries: lazy mmproj & unused RS slots): trimmed via POST /internal/vram/trim.
//   - Tier 3 (Partial Tail Weight Slabs of IDLE other-model runners): unmaps exact remaining byte deficit
//     (0 B PCIe write) while keeping the idle llama-server process warm in memory.
func (s *Scheduler) hasVMMManagedLoadedRunnerLocked() bool {
	for _, replicas := range s.loaded {
		for _, r := range replicas {
			if r == nil || r.llama == nil {
				continue
			}
			if _, ok := r.llama.(llm.VRAMVirtualizer); ok {
				return true
			}
		}
	}
	return false
}

func (s *Scheduler) reclaimVRAMForLoad(ctx context.Context, targetModelKey string, neededBytes uint64) uint64 {
	return s.reclaimVRAMForLoadOpts(ctx, targetModelKey, neededBytes, false, nil)
}

func (s *Scheduler) reclaimVRAMForLoadOpts(ctx context.Context, targetModelKey string, neededBytes uint64, idleOnly bool, onlyGPUs map[ml.DeviceID]bool) uint64 {
	if neededBytes == 0 {
		return 0
	}
	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()

	type candidate struct {
		runner     *runnerRef
		virt       llm.VRAMVirtualizer
		idle       bool
		otherModel bool
		expiresAt  time.Time
	}

	cands := make([]candidate, 0, len(runners))
	for _, r := range runners {
		if r == nil || r.llama == nil {
			continue
		}
		if len(onlyGPUs) > 0 {
			onTargetGPU := false
			for _, devID := range r.gpus {
				if onlyGPUs[devID] {
					onTargetGPU = true
					break
				}
			}
			if !onTargetGPU {
				continue
			}
		}
		virt, ok := r.llama.(llm.VRAMVirtualizer)
		if !ok {
			continue
		}
		r.refreshVRAMTelemetry(ctx)
		r.refMu.Lock()
		unloaded := r.unloaded
		idle := r.isIdleLocked()
		exp := r.expiresAt
		mKey := r.modelKey
		r.refMu.Unlock()
		if unloaded || (idleOnly && !idle) {
			continue
		}
		cands = append(cands, candidate{
			runner:     r,
			virt:       virt,
			idle:       idle,
			otherModel: mKey != targetModelKey,
			expiresAt:  exp,
		})
	}

	// Reclaim from idle other-model runners first, then shortest expiration first.
	slices.SortFunc(cands, func(a, b candidate) int {
		if a.idle != b.idle {
			if a.idle {
				return -1
			}
			return 1
		}
		if a.otherModel != b.otherModel {
			if a.otherModel {
				return -1
			}
			return 1
		}
		return cmp.Compare(a.expiresAt.UnixNano(), b.expiresAt.UnixNano())
	})

	var totalFreed uint64

	// Pass 1: Tier 1 (unpinned Radix KV slabs) + Tier 2 (idle mmproj + idle RS slots).
	for _, c := range cands {
		if totalFreed >= neededBytes {
			break
		}
		trimReq := llm.VRAMTrimRequest{
			KV:     true,
			MMProj: c.idle, // only drop mmproj when runner is idle
			RS:     true,
		}
		res, err := c.virt.TrimVRAM(ctx, trimReq)
		if err != nil {
			slog.Debug("vram tier 1/2 trim skipped", "model", c.runner.modelKey, "error", err)
			continue
		}
		c.runner.refMu.Lock()
		c.runner.applyVRAMStatusLocked(res.Status)
		donorModel := c.runner.model.Load()
		c.runner.refMu.Unlock()
		if res.FreedBytes > 0 {
			trigger := "load_fit"
			if idleOnly {
				trigger = "active_pressure"
			}
			slog.Info("vram_reclaim",
				"tier", "1-2:trim_kv_rs_mmproj",
				"donor", modelDisplayLabel(donorModel),
				"freed", format.HumanBytes2(res.FreedBytes),
				"trigger", trigger)
		}
		totalFreed += res.FreedBytes
	}

	if totalFreed >= neededBytes {
		return totalFreed
	}

	// Pass 2: Tier 3 (partial tail-slab weight parking on IDLE other-model runners ONLY).
	// Hard Tier 0 invariant: active runners (activeLoad > 0) are strictly skipped!
	for _, c := range cands {
		if totalFreed >= neededBytes {
			break
		}
		if !c.otherModel {
			continue
		}
		c.runner.refMu.Lock()
		stillIdle := !c.runner.unloaded && c.runner.isIdleLocked()
		canPark := stillIdle && c.runner.vramStatus.WeightsVMM && c.runner.vramStatus.WeightsMappedBytes > 0
		c.runner.refMu.Unlock()
		if !canPark {
			continue
		}

		deficit := neededBytes - totalFreed
		parkRes, err := c.virt.ParkWeights(ctx, deficit)
		if err != nil {
			slog.Debug("vram tier 3 partial weight park skipped", "model", c.runner.modelKey, "error", err)
			continue
		}
		c.runner.refMu.Lock()
		c.runner.applyVRAMStatusLocked(parkRes.Status)
		donorModel := c.runner.model.Load()
		c.runner.refMu.Unlock()
		if parkRes.FreedBytes > 0 {
			trigger := "load_fit"
			if idleOnly {
				trigger = "active_pressure"
			}
			donorName := modelDisplayLabel(donorModel)
			if donorName == "unknown" {
				donorName = c.runner.modelKey
			}
			slog.Info("vram_reclaim",
				"tier", "3:park_weights",
				"donor", donorName,
				"freed", format.HumanBytes2(parkRes.FreedBytes),
				"total_parked", format.HumanBytes2(parkRes.WeightsParkedBytes),
				"trigger", trigger)
			totalFreed += parkRes.FreedBytes
		}
	}

	return totalFreed
}

func validateAgingDeadlineMS(ms *int) (*time.Duration, error) {
	if ms == nil {
		return nil, nil
	}
	if *ms <= 0 {
		return nil, fmt.Errorf("aging_deadline_ms must be > 0")
	}
	d := time.Duration(*ms) * time.Millisecond
	return &d, nil
}

// wakeParkedRunnerIfNeeded ensures a partially parked idle runner reclaims its borrowed
// VRAM (via Tier 1-3 across other idle runners) and unparks its weights before execution,
// recording the 4 * T_wake anti-thrash residency quantum.
func (s *Scheduler) wakeParkedRunnerIfNeeded(ctx context.Context, runner *runnerRef) error {
	if runner == nil || runner.llama == nil {
		return nil
	}
	runner.refMu.Lock()
	parked := runner.weightsParkedBytes
	mKey := runner.modelKey
	runner.refMu.Unlock()
	if parked == 0 {
		return nil
	}
	virt, ok := runner.llama.(llm.VRAMVirtualizer)
	if !ok {
		return nil
	}
	s.reclaimVRAMForLoad(ctx, mKey, parked)
	t0 := time.Now()
	unparkRes, err := virt.UnparkWeights(ctx)
	if err != nil {
		return err
	}
	wakeDur := time.Since(t0)
	if unparkRes.ElapsedMS > 0 {
		if reported := time.Duration(unparkRes.ElapsedMS * float64(time.Millisecond)); reported > wakeDur {
			wakeDur = reported
		}
	}
	runner.refMu.Lock()
	runner.applyVRAMStatusLocked(unparkRes.Status)
	if unparkRes.RestoredBytes > 0 && unparkRes.ElapsedMS > 0.05 {
		sampleRate := float64(unparkRes.RestoredBytes) / unparkRes.ElapsedMS
		if runner.measuredPCIeBytesPerMS <= 0 {
			runner.measuredPCIeBytesPerMS = sampleRate
		} else {
			runner.measuredPCIeBytesPerMS = 0.5*runner.measuredPCIeBytesPerMS + 0.5*sampleRate
		}
	}
	runner.refMu.Unlock()
	s.recordWakeLatency(runner, wakeDur)
	return nil
}

// preFlightFitState encapsulates coarse Go pre-flight placement and slot/KV bounding
// before spawning llama-server (where C++ --fit gpu-only + VMM demand paging take over).
const (
	activeVRAMLowWatermark   = 384 * format.MebiByte
	activeVRAMTargetHeadroom = 640 * format.MebiByte
)

// reclaimForActiveVRAMHeadroom implements mid-inference cross-runner Tier 1-3 reclamation:
// whenever a GPU has at least one actively executing runner (refCount > 0 || inFlightPending > 0)
// and free physical VRAM drops below activeVRAMLowWatermark while an idle co-resident runner
// holds reclaimable VMM slabs, trim/park the idle donor before active KV expansion hits OOM.
func (s *Scheduler) reclaimForActiveVRAMHeadroom(ctx context.Context, gpus []ml.DeviceInfo) uint64 {
	if len(gpus) == 0 {
		return 0
	}
	s.loadedMu.Lock()
	runners := s.allLoadedRunnersLocked()
	s.loadedMu.Unlock()
	if len(runners) < 2 {
		return 0
	}

	var totalReclaimed uint64
	for _, g := range gpus {
		if g.Integrated || g.FreeMemory >= uint64(activeVRAMLowWatermark) {
			continue
		}
		hasActive := false
		hasIdleVMM := false
		for _, r := range runners {
			if r == nil || r.llama == nil || !slices.Contains(r.gpus, g.DeviceID) {
				continue
			}
			r.refMu.Lock()
			unloaded := r.unloaded
			idle := r.isIdleLocked()
			_, isVirt := r.llama.(llm.VRAMVirtualizer)
			r.refMu.Unlock()
			if unloaded {
				continue
			}
			if idle {
				if isVirt {
					hasIdleVMM = true
				}
			} else {
				hasActive = true
			}
		}
		if hasActive && hasIdleVMM {
			deficit := uint64(activeVRAMTargetHeadroom) - g.FreeMemory
			onlyGPU := map[ml.DeviceID]bool{g.DeviceID: true}
			totalReclaimed += s.reclaimVRAMForLoadOpts(ctx, "", deficit, true, onlyGPU)
		}
	}
	return totalReclaimed
}

func (s *Scheduler) monitorActiveVRAMPressure(ctx context.Context) {
	ticker := time.NewTicker(1500 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.loadedMu.Lock()
			runners := s.allLoadedRunnersLocked()
			s.loadedMu.Unlock()
			if len(runners) < 2 {
				continue
			}
			hasActive := false
			hasIdleVMM := false
			runnersSnap := make([]ml.FilteredRunnerDiscovery, 0, len(runners))
			for _, r := range runners {
				if r == nil || r.llama == nil {
					continue
				}
				r.refMu.Lock()
				unloaded := r.unloaded
				idle := r.isIdleLocked()
				_, isVirt := r.llama.(llm.VRAMVirtualizer)
				r.refMu.Unlock()
				if unloaded {
					continue
				}
				runnersSnap = append(runnersSnap, r)
				if idle && isVirt {
					hasIdleVMM = true
				} else if !idle {
					hasActive = true
				}
			}
			if !hasActive || !hasIdleVMM || s.getGpuFn == nil {
				continue
			}
			s.refreshAllVRAMTelemetry(ctx)
			gpus := slices.Clone(s.getGpuFn(ctx, runnersSnap))
			s.updateFreeSpace(gpus)
			if freed := s.reclaimForActiveVRAMHeadroom(ctx, gpus); freed > 0 {
				slog.Info("proactively reclaimed VRAM from idle co-resident runner for active inference headroom",
					"freed", format.HumanBytes2(freed))
			}
		}
	}
}

type preFlightFitState struct {
	sched                   *Scheduler
	req                     *LlmRequest
	f                       *gguf.Model
	loadGpus                []ml.DeviceInfo
	launchOpts              *api.Options
	availableForBatch       uint64
	flashAttention          ml.FlashAttentionType
	completion              bool
	vmmDynamic              bool
	autoParallel            bool
	canShrinkRecurrentSlots bool
	canShrinkCtx            bool
	placementSlots          int
	kvParallelScale         int
	numParallel             int
	predictedCtx            int
	batchMemory             uint64
	predicted               uint64
	predictedForLoad        uint64
}

func (pf *preFlightFitState) recompute() {
	pf.predicted = predictModelVRAMWithFA(pf.req.model, pf.f, pf.predictedCtx, pf.numParallel, pf.flashAttention)
	batchPredVRAM := predictModelVRAMWithFA(pf.req.model, pf.f, pf.predictedCtx, pf.placementSlots, pf.flashAttention)
	// On discrete CUDA/ROCm GPUs with Flash Attention enabled, VMM demand-maps only 2048 KV tokens
	// and 1 recurrent cell at boot (and lazy mmproj is deferred). Avoid artificially throttling -b 2048
	// down to 512 on the legacy 60% ratio whenever >= 2.25 GiB of physical headroom remains at startup.
	if pf.flashAttention != ml.FlashAttentionDisabled && hasVMMCapableDiscreteGPU(pf.loadGpus) {
		initVMM := llm.PredictServerVRAMForParallelWithFA(pf.req.model.ModelPath, pf.f, min(pf.predictedCtx, 2048), 1, pf.flashAttention)
		if pf.availableForBatch > initVMM+uint64(2304*format.MebiByte) {
			sixtyPctCap := pf.availableForBatch * 60 / 100
			batchPredVRAM = min(batchPredVRAM, sixtyPctCap)
		}
	}
	pf.req.applyAutomaticGenerationBatch(
		pf.completion,
		pf.predictedCtx,
		batchPredVRAM,
		pf.availableForBatch,
		pf.flashAttention,
		pf.loadGpus,
	)
	pf.launchOpts.NumBatch = pf.req.opts.NumBatch
	pf.launchOpts.NumBatch, pf.batchMemory = llm.LlamaServerBatch(pf.f, *pf.launchOpts, pf.completion)
	if pf.autoParallel && pf.launchOpts.NumBatch > 0 && pf.predictedCtx > 0 {
		maxBatchSeqs := max(1, min(pf.predictedCtx, pf.launchOpts.NumBatch))
		if pf.numParallel > maxBatchSeqs {
			pf.numParallel = maxBatchSeqs
		}
	}
	pf.predicted = predictModelVRAMWithFA(pf.req.model, pf.f, pf.predictedCtx, pf.numParallel, pf.flashAttention)
	pf.predictedForLoad = pf.predicted + pf.batchMemory
}

func hasVMMCapableDiscreteGPU(gpus []ml.DeviceInfo) bool {
	if len(gpus) == 0 {
		return false
	}
	hipVMMDisabled := strings.TrimSpace(os.Getenv("GGML_HIP_VMM")) == "0"
	for _, g := range gpus {
		if g.Integrated {
			return false
		}
		if strings.EqualFold(g.Library, "CUDA") {
			continue
		}
		if strings.EqualFold(g.Library, "ROCm") {
			// Match ggml-cuda.cu runtime guard: RDNA4 (gfx12xx, ComputeMajor == 12) and GGML_HIP_VMM=0 disable HIP VMM.
			if hipVMMDisabled || g.ComputeMajor == 12 || strings.HasPrefix(strings.ToLower(g.GFXTarget), "gfx12") {
				return false
			}
			continue
		}
		return false
	}
	return true
}

func (pf *preFlightFitState) exceedsSafeCap(capBytes uint64) bool {
	reserve := autoFitRuntimeReserve(pf.req.model, pf.f, pf.batchMemory)
	return pf.predictedForLoad > capBytes || capBytes <= reserve || pf.predictedForLoad > capBytes-reserve
}

func (pf *preFlightFitState) fitToCap(placementGpus []ml.DeviceInfo, capBytes uint64) {
	if capBytes == 0 {
		return
	}
	if pf.autoParallel {
		if capped := capAutoParallelSlotsForVRAMWithFA(pf.req.model, pf.f, pf.predictedCtx, pf.batchMemory, pf.numParallel, capBytes, pf.flashAttention); capped != pf.numParallel {
			pf.numParallel = capped
			pf.recompute()
		}
	}
	noExplicitKVBudget := pf.completion && pf.sched.KVVRAMBudget() == ""
	if noExplicitKVBudget && pf.exceedsSafeCap(capBytes) {
		minSingleCtx := llm.AlignPagedKVTokens(effectiveModelContext(pf.req.opts.NumCtx, pf.f))
		if pf.predictedCtx > minSingleCtx {
			targetPool := max(maxFittingPagedKVTokensWithFA(pf.req.model, pf.f, pf.numParallel, pf.batchMemory, capBytes, pf.flashAttention), minSingleCtx)
			if targetPool < pf.predictedCtx {
				pf.predictedCtx = targetPool
				pf.recompute()
			}
		}
	}
	if !pf.autoParallel && pf.canShrinkRecurrentSlots && pf.predictedForLoad > capBytes {
		for pf.numParallel > 1 && pf.predictedForLoad > capBytes {
			pf.numParallel--
			pf.recompute()
		}
	}
	if pf.canShrinkCtx && noExplicitKVBudget && pf.exceedsSafeCap(capBytes) {
		if pf.canShrinkRecurrentSlots && pf.numParallel > 1 {
			pf.numParallel = 1
			pf.recompute()
		}
		if pf.exceedsSafeCap(capBytes) {
			targetAutoCtx := max(maxFittingPagedKVTokensWithFA(pf.req.model, pf.f, pf.numParallel, pf.batchMemory, capBytes, pf.flashAttention), 4096)
			if targetAutoCtx < pf.req.opts.NumCtx {
				pf.req.opts.NumCtx = targetAutoCtx
				pf.launchOpts.NumCtx = targetAutoCtx
				pf.predictedCtx = min(pf.sched.resolvePagedKVPoolTokensDynamic(pf.req.opts.NumCtx, pf.f, placementGpus, pf.kvParallelScale, pf.completion, pf.vmmDynamic && pf.req.numCtxAuto), targetAutoCtx)
				pf.recompute()
			}
		}
	}
	for pf.canShrinkCtx && pf.exceedsSafeCap(capBytes) {
		nextCtx, ok := nextLowerAutoNumCtx(effectiveModelContext(pf.req.opts.NumCtx, pf.f))
		if !ok || nextCtx >= pf.req.opts.NumCtx {
			break
		}
		pf.req.opts.NumCtx = nextCtx
		pf.launchOpts.NumCtx = nextCtx
		pf.predictedCtx = pf.sched.resolvePagedKVPoolTokensDynamic(pf.req.opts.NumCtx, pf.f, placementGpus, pf.kvParallelScale, pf.completion, pf.vmmDynamic && pf.req.numCtxAuto)
		pf.recompute()
	}
}
