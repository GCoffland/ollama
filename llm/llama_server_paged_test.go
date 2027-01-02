package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

func TestParseKVVRAMBudgetBytes(t *testing.T) {
	gpus := []ml.DeviceInfo{
		{
			DeviceID:    ml.DeviceID{ID: "0", Library: "ROCm"},
			TotalMemory: 32 * format.GibiByte,
			FreeMemory:  20 * format.GibiByte,
		},
	}

	// Explicit human byte string
	b1, ok := ParseKVVRAMBudgetBytes("4GiB", gpus)
	if !ok || b1 != 4*format.GibiByte {
		t.Fatalf("ParseKVVRAMBudgetBytes(4GiB) = (%d, %v), want (%d, true)", b1, ok, uint64(4*format.GibiByte))
	}

	b2, ok := ParseKVVRAMBudgetBytes("512MiB", gpus)
	if !ok || b2 != 512*format.MebiByte {
		t.Fatalf("ParseKVVRAMBudgetBytes(512MiB) = (%d, %v), want (%d, true)", b2, ok, uint64(512*format.MebiByte))
	}

	// Fraction of available free VRAM across assigned GPUs
	b3, ok := ParseKVVRAMBudgetBytes("0.5", gpus)
	if !ok || b3 != 10*format.GibiByte {
		t.Fatalf("ParseKVVRAMBudgetBytes(0.5) = (%d, %v), want (%d, true)", b3, ok, uint64(10*format.GibiByte))
	}

	// Percentage form
	b4, ok := ParseKVVRAMBudgetBytes("25%", gpus)
	if !ok || b4 != 5*format.GibiByte {
		t.Fatalf("ParseKVVRAMBudgetBytes(25%%) = (%d, %v), want (%d, true)", b4, ok, uint64(5*format.GibiByte))
	}

	// Empty / invalid
	if _, ok := ParseKVVRAMBudgetBytes("", gpus); ok {
		t.Fatalf("expected empty budget to return ok=false")
	}
	if _, ok := ParseKVVRAMBudgetBytes("invalid", gpus); ok {
		t.Fatalf("expected invalid budget to return ok=false")
	}
}

func TestAlignPagedKVTokensAndCLIArgs(t *testing.T) {
	// Must align to 16-token physical page size
	if got := AlignPagedKVTokens(4090); got != 4096 {
		t.Fatalf("AlignPagedKVTokens(4090) = %d, want 4096", got)
	}
	if got := AlignPagedKVTokens(10); got != 16 {
		t.Fatalf("AlignPagedKVTokens(10) = %d, want 16", got)
	}

	launch := llamaServerLaunchConfig{
		modelPath:    "/tmp/fake.gguf",
		modelArch:    "qwen35",
		opts:         api.Options{Runner: api.Runner{NumCtx: 4096, NumGPU: -1}},
		numParallel:  16,
		kvPoolTokens: 8192,
		kvCacheType:  "q8_0",
		config:       LlamaServerConfig{GPUOnly: true},
		gpus: []ml.DeviceInfo{
			{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, TotalMemory: 32 * format.GibiByte, FreeMemory: 32 * format.GibiByte},
		},
	}

	args := buildLlamaServerCLIParams(launch, 18080)
	if !slices.Contains(args, "--kv-unified") {
		t.Fatalf("expected --kv-unified in completion CLI args, got %v", args)
	}
	cIdx := slices.Index(args, "-c")
	if cIdx < 0 || cIdx+1 >= len(args) || args[cIdx+1] != "8192" {
		t.Fatalf("expected -c 8192 (decoupled from 4096*16=65536), got %v", args)
	}
	npIdx := slices.Index(args, "-np")
	if npIdx < 0 || npIdx+1 >= len(args) || args[npIdx+1] != "16" {
		t.Fatalf("expected -np 16 dynamic slot pool, got %v", args)
	}
}

func TestFetchKVPagedStatsFromPropsEndpoint(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/props" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"total_slots": 16,
			"kv_cache": {
				"paged": true,
				"page_size": 16,
				"total_pages": 256,
				"free_pages": 180,
				"used_pages": 76,
				"pinned_pages": 36,
				"evictable_radix_pages": 40,
				"radix_cached_pages": 60,
				"radix_hit_tokens": 1280,
				"recurrent_checkpoints": 3,
				"total_tokens": 4096,
				"free_tokens": 3520,
				"used_tokens": 576
			}
		}`))
	}))
	defer srv.Close()

	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatal(err)
	}

	runner := &llamaServerRunner{
		port:   port,
		client: srv.Client(),
	}

	st, ok := runner.FetchKVPagedStats(context.Background())
	if !ok || !st.Paged {
		t.Fatalf("FetchKVPagedStats returned ok=%v, paged=%v", ok, st.Paged)
	}
	if st.PageSize != 16 || st.TotalPages != 256 || st.PinnedPages != 36 || st.EvictableRadixPages != 40 {
		t.Fatalf("unexpected page counts: %+v", st)
	}
	if st.TotalTokens != 4096 || st.UsedTokens != 576 || st.FreeTokens != 3520 || st.RadixHitTokens != 1280 || st.RecurrentCheckpoints != 3 {
		t.Fatalf("unexpected token/radix stats: %+v", st)
	}
}

func TestComputePagedKVTokensFromBudgetStandardAndHybrid(t *testing.T) {
	// Standard 32-layer GQA transformer: 8 KV heads, head_dim=128 (4096/32)
	// f16: 32 * 8 * (128+128) * 2 = 131,072 bytes/token (128 KiB/token) => 512 MiB = 4096 tokens
	stdModel := loadTestGGUF(t, gguftest.KV{
		"general.architecture":        "llama",
		"llama.block_count":           uint32(32),
		"llama.embedding_length":      uint32(4096),
		"llama.attention.head_count":  uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"llama.context_length":        uint32(131072),
	})
	gotStd := ComputePagedKVTokensFromBudget(stdModel, "f16", 512*format.MebiByte, 2048)
	if gotStd != 4096 {
		t.Fatalf("standard f16 512MiB budget tokens = %d, want 4096", gotStd)
	}

	// Hybrid Qwen3.5/Qwen3.8 27B geometry: 64 total layers, full_attention_interval=4 (16 causal layers),
	// 4 KV heads on causal layers, key_length=256, value_length=256, q8_0 KV cache:
	// 16 * 4 * (256+256) * (34/32) = 34,816 bytes/token => 2,281,701,376 bytes = 65,536 tokens
	hybridKVHeads := make([]uint32, 64)
	for i := 3; i < 64; i += 4 {
		hybridKVHeads[i] = 4
	}
	hybridModel := loadTestGGUF(t, gguftest.KV{
		"general.architecture":           "qwen35",
		"qwen35.block_count":             uint32(64),
		"qwen35.embedding_length":        uint32(5120),
		"qwen35.attention.head_count":    uint32(24),
		"qwen35.attention.head_count_kv": hybridKVHeads,
		"qwen35.attention.key_length":    uint32(256),
		"qwen35.attention.value_length":  uint32(256),
		"qwen35.full_attention_interval": uint32(4),
		"qwen35.context_length":          uint32(262144),
	})
	gotHybrid := ComputePagedKVTokensFromBudget(hybridModel, "q8_0", 2281701376, 4096)
	if gotHybrid != 65536 {
		t.Fatalf("hybrid q8_0 budget tokens = %d, want 65536", gotHybrid)
	}

	// FP8 (f8_e4m3 = 1.0 byte/elem) on standard 32-layer model doubles capacity vs f16 (512 MiB -> 8192 tokens)
	gotFP8 := ComputePagedKVTokensFromBudget(stdModel, "f8_e4m3", 512*format.MebiByte, 2048)
	if gotFP8 != 8192 {
		t.Fatalf("standard f8_e4m3 512MiB budget tokens = %d, want 8192", gotFP8)
	}

	// F32 (4.0 bytes/elem) halves capacity vs f16 (512 MiB -> 2048 tokens)
	gotF32 := ComputePagedKVTokensFromBudget(stdModel, "f32", 512*format.MebiByte, 1024)
	if gotF32 != 2048 {
		t.Fatalf("standard f32 512MiB budget tokens = %d, want 2048", gotF32)
	}

	// Hybrid + built-in MTP (nextn_predict_layers=1 adds 1 f16 draft KV layer = 4 * 512 * 2 = 4096 bytes/token -> 38,912 bytes/token)
	hybridMTPModel := loadTestGGUF(t, gguftest.KV{
		"general.architecture":           "qwen35",
		"qwen35.block_count":             uint32(64),
		"qwen35.embedding_length":        uint32(5120),
		"qwen35.attention.head_count":    uint32(24),
		"qwen35.attention.head_count_kv": hybridKVHeads,
		"qwen35.attention.key_length":    uint32(256),
		"qwen35.attention.value_length":  uint32(256),
		"qwen35.full_attention_interval": uint32(4),
		"qwen35.nextn_predict_layers":    uint32(1),
		"qwen35.context_length":          uint32(262144),
	})
	gotHybridMTP := ComputePagedKVTokensFromBudget(hybridMTPModel, "q8_0", 38912*32768, 4096)
	if gotHybridMTP != 32768 {
		t.Fatalf("hybrid+MTP q8_0 budget tokens = %d, want 32768", gotHybridMTP)
	}
}

func TestPredictServerVRAMHybridQuantizedAndRecurrentSlots(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")

	// Hybrid Gated DeltaNet + MTP model using scalar head_count_kv + full_attention_interval=4
	// (16 causal full-attention layers + 48 recurrent layers + 1 f16 MTP draft layer).
	hybridPath, hybridModel := writeTestGGUF(t, gguftest.KV{
		"general.architecture":           "qwen35",
		"qwen35.block_count":             uint32(64),
		"qwen35.embedding_length":        uint32(5120),
		"qwen35.attention.head_count":    uint32(24),
		"qwen35.attention.head_count_kv": uint32(4),
		"qwen35.attention.key_length":    uint32(256),
		"qwen35.attention.value_length":  uint32(256),
		"qwen35.full_attention_interval": uint32(4),
		"qwen35.nextn_predict_layers":    uint32(1),
		"qwen35.ssm.conv_kernel":         uint32(4),
		"qwen35.ssm.inner_size":          uint32(8192),
		"qwen35.ssm.state_size":          uint32(128),
		"qwen35.ssm.group_count":         uint32(16),
		"qwen35.context_length":          uint32(262144),
	}, nil)

	const weightsSize = uint64(30_201_577_088) // ~28.13 GiB
	if err := os.Truncate(hybridPath, int64(weightsSize)); err != nil {
		t.Fatal(err)
	}
	var err error
	hybridModel, err = LoadModel(hybridPath, 1024)
	if err != nil {
		t.Fatal(err)
	}

	// At 65,536 context with q8_0 KV:
	// KV = 65,536 * 38,912 B/tok = 2,550,136,832 B (~2.375 GiB)
	// 1 recurrent slot across 48 layers = 48 * ((3 * (8192 + 2*16*128)) + (128 * 8192)) * 4 B = 208,404,480 B (~198.75 MiB)
	// Total for 1 slot must fit comfortably inside 31.5 GiB usable VRAM (not 41.4 GiB from naive 64-layer f16 math).
	const usable32GiBGPU = uint64(33_863_761_920)
	got1Slot := PredictServerVRAM(hybridPath, hybridModel, 65536)
	wantKV := uint64(65536) * 38912
	wantRecurrentPerSlot := ComputeRecurrentBytesPerSlot(hybridModel)
	if wantRecurrentPerSlot != 230_031_360 {
		t.Fatalf("ComputeRecurrentBytesPerSlot(hybrid+MTP) = %d, want 230031360", wantRecurrentPerSlot)
	}
	want1Slot := weightsSize + wantKV + wantRecurrentPerSlot
	if got1Slot != want1Slot {
		t.Fatalf("PredictServerVRAM(1 slot) = %d, want %d", got1Slot, want1Slot)
	}
	if got1Slot >= usable32GiBGPU {
		t.Fatalf("PredictServerVRAM(1 slot) = %d exceeds 31.5 GiB usable cap %d", got1Slot, usable32GiBGPU)
	}

	// 16 parallel slots multiply recurrent state by 16 (~3.11 GiB), exceeding 31.5 GiB so auto-parallel knows to cap slots.
	got16Slots := PredictServerVRAMForParallel(hybridPath, hybridModel, 65536, 16)
	want16Slots := weightsSize + wantKV + 16*wantRecurrentPerSlot
	if got16Slots != want16Slots {
		t.Fatalf("PredictServerVRAMForParallel(16 slots) = %d, want %d", got16Slots, want16Slots)
	}
	if got16Slots <= usable32GiBGPU {
		t.Fatalf("expected 16 recurrent slots (%d B) to exceed 31.5 GiB usable cap (%d B)", got16Slots, usable32GiBGPU)
	}

	// Pure-attention transformer has 0 recurrent slot overhead regardless of parallel slot count.
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "f16")
	stdPath, stdModel := writeTestGGUF(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"llama.context_length":          uint32(131072),
	}, nil)
	if rec := ComputeRecurrentBytesPerSlot(stdModel); rec != 0 {
		t.Fatalf("ComputeRecurrentBytesPerSlot(pure-attn) = %d, want 0", rec)
	}
	if PredictServerVRAMForParallel(stdPath, stdModel, 8192, 16) != PredictServerVRAM(stdPath, stdModel, 8192) {
		t.Fatalf("pure-attention unified paged KV VRAM must not scale with slot descriptors")
	}
}

func TestPredictServerVRAMQuantizedGGUFRecurrentLayersBoolArrayAndArchDefault(t *testing.T) {
	// llama-quantize (llama-model-saver.cpp) omits full_attention_interval, collapses uniform
	// head_count_kv to a scalar (4), and writes attention.recurrent_layers as a bool array of length n_layer_all (65).
	recFlags := make([]bool, 65)
	for i := 0; i < 64; i++ {
		recFlags[i] = (i+1)%4 != 0
	}
	recFlags[64] = false // MTP layer is non-recurrent

	quantSavedModel := loadTestGGUF(t, gguftest.KV{
		"general.architecture":               "qwen35",
		"qwen35.block_count":                 uint32(64),
		"qwen35.embedding_length":            uint32(5120),
		"qwen35.attention.head_count":        uint32(24),
		"qwen35.attention.head_count_kv":     uint32(4),
		"qwen35.attention.key_length":        uint32(256),
		"qwen35.attention.value_length":      uint32(256),
		"qwen35.attention.recurrent_layers":  recFlags,
		"qwen35.nextn_predict_layers":        uint32(1),
		"qwen35.ssm.conv_kernel":             uint32(4),
		"qwen35.ssm.inner_size":              uint32(8192),
		"qwen35.ssm.state_size":              uint32(128),
		"qwen35.ssm.group_count":             uint32(16),
		"qwen35.context_length":              uint32(262144),
	})
	if gotKV := ComputeKVBytesPerToken(quantSavedModel, "q8_0"); gotKV != 38912 {
		t.Fatalf("ComputeKVBytesPerToken(recurrent_layers bool[]) = %d, want 38912", gotKV)
	}
	if gotRec := ComputeRecurrentBytesPerSlot(quantSavedModel); gotRec != 230_031_360 {
		t.Fatalf("ComputeRecurrentBytesPerSlot(recurrent_layers bool[]) = %d, want 230031360", gotRec)
	}

	// qwen35.cpp also defaults full_attn_interval = 4 when both recurrent_layers and full_attention_interval are omitted.
	archDefaultModel := loadTestGGUF(t, gguftest.KV{
		"general.architecture":           "qwen35",
		"qwen35.block_count":             uint32(64),
		"qwen35.embedding_length":        uint32(5120),
		"qwen35.attention.head_count":    uint32(24),
		"qwen35.attention.head_count_kv": uint32(4),
		"qwen35.attention.key_length":    uint32(256),
		"qwen35.attention.value_length":  uint32(256),
		"qwen35.nextn_predict_layers":    uint32(1),
		"qwen35.ssm.conv_kernel":         uint32(4),
		"qwen35.ssm.inner_size":          uint32(8192),
		"qwen35.ssm.state_size":          uint32(128),
		"qwen35.ssm.group_count":         uint32(16),
		"qwen35.context_length":          uint32(262144),
	})
	if gotKV := ComputeKVBytesPerToken(archDefaultModel, "q8_0"); gotKV != 38912 {
		t.Fatalf("ComputeKVBytesPerToken(qwen35 default interval=4) = %d, want 38912", gotKV)
	}
	if gotRec := ComputeRecurrentBytesPerSlot(archDefaultModel); gotRec != 230_031_360 {
		t.Fatalf("ComputeRecurrentBytesPerSlot(qwen35 default interval=4) = %d, want 230031360", gotRec)
	}

	// Legacy Ollama qwen35 GGUFs store MTP weights under "mtp.*" tensors without setting nextn_predict_layers.
	_, legacyMTPModel := writeTestGGUF(t, gguftest.KV{
		"general.architecture":           "qwen35",
		"qwen35.block_count":             uint32(64),
		"qwen35.embedding_length":        uint32(5120),
		"qwen35.attention.head_count":    uint32(24),
		"qwen35.attention.head_count_kv": uint32(4),
		"qwen35.attention.key_length":    uint32(256),
		"qwen35.attention.value_length":  uint32(256),
		"qwen35.ssm.conv_kernel":         uint32(4),
		"qwen35.ssm.inner_size":          uint32(8192),
		"qwen35.ssm.state_size":          uint32(128),
		"qwen35.ssm.group_count":         uint32(16),
		"qwen35.context_length":          uint32(262144),
	}, []*gguftest.Tensor{
		{Name: "mtp.0.attn_q.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})
	if gotNextN := EffectiveNextNPredictLayers(legacyMTPModel); gotNextN != 1 {
		t.Fatalf("EffectiveNextNPredictLayers(legacy mtp.* tensors) = %d, want 1", gotNextN)
	}
	if gotKV := ComputeKVBytesPerToken(legacyMTPModel, "q8_0"); gotKV != 38912 {
		t.Fatalf("ComputeKVBytesPerToken(legacy mtp.* tensors) = %d, want 38912", gotKV)
	}
	if gotRec := ComputeRecurrentBytesPerSlot(legacyMTPModel); gotRec != 230_031_360 {
		t.Fatalf("ComputeRecurrentBytesPerSlot(legacy mtp.* tensors) = %d, want 230031360", gotRec)
	}
}

func TestMemoryParsingWriterPreservesTrunkAlongsideSpeculativeMTPAndSplitWrites(t *testing.T) {
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, Name: "ROCm0"},
	}
	logs := "" +
		"load_tensors:          ROCm0 model buffer size = 15600.00 MiB\n" +
		"load_tensors:          CPU_Mapped model buffer size =  1288.00 MiB\n" +
		"llama_kv_cache:        ROCm0 KV buffer size =  9088.00 MiB\n" +
		"llama_memory_recurrent: ROCm0 RS buffer size =  3328.00 MiB\n" +
		"sched_reserve:         ROCm0 compute buffer size =   503.81 MiB\n" +
		"sched_reserve:     ROCm_Host compute buffer size =   101.78 MiB\n" +
		"spec common_specu: adding speculative implementation 'draft-mtp'\n" +
		"llama_kv_cache:        ROCm0 KV buffer size =   640.00 MiB\n" +
		"h_nextn_dev_alloc:     ROCm0 h_nextn buffer size =    10.08 MiB\n" +
		"sched_reserve:         ROCm0 compute buffer size =   159.77 MiB\n" +
		"srv    load_model: speculative decoding context initialized\n" +
		"mtmd_model:            ROCm0 model buffer size =   887.99 MiB\n" +
		"mtmd_context:          ROCm0 compute buffer size =   248.10 MiB\n"

	mibToBytes := func(mib float64) uint64 { return uint64(mib * 1024 * 1024) }
	wantVRAM := mibToBytes(15600.00) +
		mibToBytes(9088.00) +
		mibToBytes(3328.00) +
		mibToBytes(503.81) +
		mibToBytes(640.00) +
		mibToBytes(10.08) +
		mibToBytes(159.77) +
		mibToBytes(887.99) +
		mibToBytes(248.10)

	// 1. Single Write(b) containing both trunk and speculative/MTP buffers
	runnerSingle := &llamaServerRunner{
		gpus:             gpus,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
	}
	var sinkSingle bytes.Buffer
	mwSingle := &memoryParsingWriter{inner: &sinkSingle, runner: runnerSingle}
	if _, err := mwSingle.Write([]byte(logs)); err != nil {
		t.Fatal(err)
	}
	if got := runnerSingle.VRAMByGPU(gpus[0].DeviceID); got != wantVRAM {
		t.Fatalf("single-chunk VRAMByGPU = %d (%.2f MiB), want %d (%.2f MiB)",
			got, float64(got)/(1024*1024), wantVRAM, float64(wantVRAM)/(1024*1024))
	}

	// 2. Arbitrarily split 11-byte Write(b) chunks cutting across newlines and numbers
	runnerSplit := &llamaServerRunner{
		gpus:             gpus,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
	}
	var sinkSplit bytes.Buffer
	mwSplit := &memoryParsingWriter{inner: &sinkSplit, runner: runnerSplit}
	raw := []byte(logs)
	for i := 0; i < len(raw); i += 11 {
		end := min(i+11, len(raw))
		if _, err := mwSplit.Write(raw[i:end]); err != nil {
			t.Fatal(err)
		}
	}
	if got := runnerSplit.VRAMByGPU(gpus[0].DeviceID); got != wantVRAM {
		t.Fatalf("split-chunk VRAMByGPU = %d (%.2f MiB), want %d (%.2f MiB)",
			got, float64(got)/(1024*1024), wantVRAM, float64(wantVRAM)/(1024*1024))
	}
}

func TestPredictServerVRAMSubtractsCPUResidentTokenEmbdOnlyWhenOutputUntied(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")

	baseKV := gguftest.KV{
		"general.architecture":           "llama",
		"llama.block_count":              uint32(4),
		"llama.embedding_length":         uint32(64),
		"llama.attention.head_count":     uint32(4),
		"llama.attention.head_count_kv":  uint32(4),
		"llama.attention.key_length":     uint32(16),
		"llama.attention.value_length":   uint32(16),
		"llama.context_length":           uint32(4096),
	}

	// 1. Untied LM head: token_embd.weight lives exclusively on CPU (pimpl->dev_input = cpu_dev),
	// while output.weight lives on GPU (pimpl->dev_output).
	untiedPath, untiedModel := writeTestGGUF(t, baseKV, []*gguftest.Tensor{
		{Name: "token_embd.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{64, 1024}, WriterTo: bytes.NewReader(make([]byte, 64*1024*4))},
		{Name: "output.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{64, 1024}, WriterTo: bytes.NewReader(make([]byte, 64*1024*4))},
		{Name: "blk.0.attn_q.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{64, 64}, WriterTo: bytes.NewReader(make([]byte, 64*64*4))},
	})
	const wantTokEmbdBytes = uint64(64 * 1024 * 4) // 262,144 B on CPU
	gotUntied0 := PredictServerVRAMForParallel(untiedPath, untiedModel, 0, 1)
	wantUntied0 := untiedModel.FileSize() - wantTokEmbdBytes
	if gotUntied0 != wantUntied0 {
		t.Fatalf("PredictServerVRAMForParallel(untied, ctx=0) = %d, want %d (must subtract CPU-pinned token_embd.weight %d B)",
			gotUntied0, wantUntied0, wantTokEmbdBytes)
	}

	// 2. Weight-tied LM head (output.weight omitted): llama.cpp duplicates token_embd.weight onto GPU dev_output,
	// so on-disk token_embd.weight bytes DO consume GPU VRAM and must NOT be subtracted.
	tiedPath, tiedModel := writeTestGGUF(t, baseKV, []*gguftest.Tensor{
		{Name: "token_embd.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{64, 1024}, WriterTo: bytes.NewReader(make([]byte, 64*1024*4))},
		{Name: "blk.0.attn_q.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{64, 64}, WriterTo: bytes.NewReader(make([]byte, 64*64*4))},
	})
	gotTied0 := PredictServerVRAMForParallel(tiedPath, tiedModel, 0, 1)
	if gotTied0 != tiedModel.FileSize() {
		t.Fatalf("PredictServerVRAMForParallel(tied, ctx=0) = %d, want %d (tied token_embd is duplicated to GPU output)",
			gotTied0, tiedModel.FileSize())
	}
}

func writeMinimalExecutableLlamaGGUF(t *testing.T) string {
	t.Helper()
	const (
		nEmbd  = 256
		nFF    = 512
		nHead  = 4
		nLayer = 4
		nVocab = 16
	)
	f32Tensor := func(name string, shape ...uint64) *gguftest.Tensor {
		elems := uint64(1)
		for _, d := range shape {
			elems *= d
		}
		return &gguftest.Tensor{
			Name:     name,
			Type:     gguf.TensorTypeF32,
			Shape:    shape,
			WriterTo: bytes.NewReader(make([]byte, elems*4)),
		}
	}
	toks := make([]string, nVocab)
	scores := make([]float32, nVocab)
	tokTypes := make([]int32, nVocab)
	for i := range nVocab {
		toks[i] = "t" + strconv.Itoa(i)
		tokTypes[i] = 1
	}
	tensors := []*gguftest.Tensor{
		f32Tensor("token_embd.weight", nEmbd, nVocab),
		f32Tensor("output_norm.weight", nEmbd),
		f32Tensor("output.weight", nEmbd, nVocab),
	}
	for l := range nLayer {
		pfx := fmt.Sprintf("blk.%d.", l)
		tensors = append(tensors,
			f32Tensor(pfx+"attn_norm.weight", nEmbd),
			f32Tensor(pfx+"attn_q.weight", nEmbd, nEmbd),
			f32Tensor(pfx+"attn_k.weight", nEmbd, nEmbd),
			f32Tensor(pfx+"attn_v.weight", nEmbd, nEmbd),
			f32Tensor(pfx+"attn_output.weight", nEmbd, nEmbd),
			f32Tensor(pfx+"ffn_norm.weight", nEmbd),
			f32Tensor(pfx+"ffn_gate.weight", nEmbd, nFF),
			f32Tensor(pfx+"ffn_up.weight", nEmbd, nFF),
			f32Tensor(pfx+"ffn_down.weight", nFF, nEmbd),
		)
	}
	path, _ := writeTestGGUF(t, gguftest.KV{
		"general.architecture":               "llama",
		"llama.context_length":               uint32(32768),
		"llama.embedding_length":             uint32(nEmbd),
		"llama.feed_forward_length":          uint32(nFF),
		"llama.block_count":                  uint32(nLayer),
		"llama.attention.head_count":             uint32(nHead),
		"llama.attention.head_count_kv":          uint32(nHead),
		"llama.attention.layer_norm_rms_epsilon": float32(1e-5),
		"llama.rope.freq_base":                   float32(10000.0),
		"tokenizer.ggml.model":               "llama",
		"tokenizer.ggml.tokens":              toks,
		"tokenizer.ggml.scores":              scores,
		"tokenizer.ggml.token_type":          tokTypes,
		"tokenizer.ggml.bos_token_id":        uint32(0),
		"tokenizer.ggml.eos_token_id":        uint32(1),
	}, tensors)
	return path
}

type lockedTestBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedTestBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedTestBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestLlamaServerCPPExactGPUOnlyFitAndReject(t *testing.T) {
	serverBin := filepath.Join("..", "build", "lib", "ollama", "llama-server")
	rocmDir := filepath.Join("..", "build", "lib", "ollama", "rocm_v7_2")
	hipBackend := filepath.Join(rocmDir, "libggml-hip.so")
	if _, err := os.Stat(serverBin); err != nil {
		t.Skip("compiled build/lib/ollama/llama-server not present")
	}
	if _, err := os.Stat(hipBackend); err != nil {
		t.Skip("compiled build/lib/ollama/rocm_v7_2/libggml-hip.so not present")
	}

	baseDir := filepath.Dir(serverBin)
	ldPath := strings.Join([]string{baseDir, rocmDir, "/opt/rocm/lib", "/opt/rocm/lib/rocm_sysdeps/lib"}, ":")
	listCmd := exec.Command(serverBin, "--list-devices")
	listCmd.Env = append(os.Environ(),
		"LD_LIBRARY_PATH="+ldPath,
		"GGML_BACKEND_PATH="+hipBackend,
	)
	listOut, err := listCmd.CombinedOutput()
	if err != nil {
		t.Skipf("llama-server --list-devices unavailable: %v (%s)", err, string(listOut))
	}
	reFree := regexp.MustCompile(`(\d+)\s+MiB free`)
	m := reFree.FindStringSubmatch(string(listOut))
	if len(m) < 2 {
		t.Skipf("no GPU device with free MiB detected: %s", string(listOut))
	}
	freeMiB, err := strconv.Atoi(m[1])
	if err != nil || freeMiB < 128 {
		t.Skipf("insufficient free GPU VRAM for live C++ fit test: %s", string(listOut))
	}

	ggufPath := writeMinimalExecutableLlamaGGUF(t)

	// 1. Impossible --fit-target (> total free VRAM) in --fit gpu-only mode MUST fail cleanly
	// with OLLAMA_GPU_ONLY diagnostic and NEVER spill layers to CPU.
	ctxReject, cancelReject := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancelReject()
	rejectCmd := exec.CommandContext(ctxReject, serverBin,
		"--model", ggufPath,
		"--host", "127.0.0.1",
		"--port", "0",
		"--no-webui",
		"--offline",
		"-c", "512",
		"-np", "1",
		"--kv-unified",
		"-ngl", "all",
		"--fit", "gpu-only",
		"--fit-target", strconv.Itoa(freeMiB+512),
		"--fit-ctx", "256",
		"--fit-min-slots", "1",
	)
	rejectCmd.Env = listCmd.Env
	rejectOut, rejectErr := rejectCmd.CombinedOutput()
	if rejectErr == nil {
		t.Fatalf("expected --fit gpu-only with impossible margin to fail instead of spilling to CPU, output:\n%s", string(rejectOut))
	}
	if !strings.Contains(string(rejectOut), "OLLAMA_GPU_ONLY:") {
		t.Fatalf("expected C++ --fit gpu-only failure output to contain OLLAMA_GPU_ONLY:, got:\n%s", string(rejectOut))
	}

	// 2. Tight --fit-target leaving ~96 MiB budget on GPU: -c 32768 (~256 MiB f16 KV) exceeds budget,
	// so C++ --fit gpu-only must right-size unified paged KV pool down onto an exact 16-token boundary
	// (>= 256, < 32768), load 5/5 layers onto GPU, and serve /props + /completion over ROCm 10.2 VMM!
	if freeMiB < 512 {
		t.Skipf("skipping positive tight-fit check; freeMiB=%d < 512", freeMiB)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	runner := &llamaServerRunner{
		options:          api.Options{Runner: api.Runner{NumCtx: 32768}},
		gpus:             []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, Name: "ROCm0"}},
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
	}
	var logBuf lockedTestBuffer
	mw := &memoryParsingWriter{inner: &logBuf, runner: runner}

	ctxFit, cancelFit := context.WithTimeout(t.Context(), 25*time.Second)
	defer cancelFit()
	fitCmd := exec.CommandContext(ctxFit, serverBin,
		"--model", ggufPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--no-webui",
		"--offline",
		"--verbose",
		"-c", "32768",
		"-np", "2",
		"--kv-unified",
		"-ngl", "all",
		"--fit", "gpu-only",
		"--fit-target", strconv.Itoa(freeMiB-256),
		"--fit-ctx", "256",
		"--fit-min-slots", "1",
	)
	fitCmd.Env = listCmd.Env
	fitCmd.Stdout = mw
	fitCmd.Stderr = mw
	if err := fitCmd.Start(); err != nil {
		t.Fatal(err)
	}
	waitCh := make(chan error, 1)
	go func() {
		defer close(waitCh)
		waitCh <- fitCmd.Wait()
	}()
	defer func() {
		_ = fitCmd.Process.Kill()
		<-waitCh
	}()

	healthURL := fmt.Sprintf("http://127.0.0.1:%d/health", port)
	ready := false
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		select {
		case wErr := <-waitCh:
			t.Fatalf("llama-server exited early (%v) under --fit gpu-only:\n%s", wErr, logBuf.String())
		default:
		}
		resp, hErr := http.Get(healthURL)
		if hErr == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !ready {
		t.Fatalf("llama-server failed to reach healthy state under --fit gpu-only:\n%s", logBuf.String())
	}

	propsResp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/props", port))
	if err != nil {
		t.Fatal(err)
	}
	defer propsResp.Body.Close()
	var props struct {
		KVCache struct {
			Paged       bool `json:"paged"`
			TotalTokens int  `json:"total_tokens"`
		} `json:"kv_cache"`
	}
	if err := json.NewDecoder(propsResp.Body).Decode(&props); err != nil {
		t.Fatal(err)
	}
	if !props.KVCache.Paged || props.KVCache.TotalTokens < 256 || props.KVCache.TotalTokens >= 32768 || props.KVCache.TotalTokens%16 != 0 {
		t.Fatalf("expected C++ --fit gpu-only to right-size paged KV pool into [256, 32768) divisible by 16, got %+v\nlogs:\n%s",
			props.KVCache, logBuf.String())
	}
	if gotCtx := runner.ContextLength(); gotCtx != props.KVCache.TotalTokens {
		t.Fatalf("runner.ContextLength() = %d, want C++-fitted %d", gotCtx, props.KVCache.TotalTokens)
	}
	if !strings.Contains(logBuf.String(), "VMM: yes") {
		t.Fatalf("expected discrete GPU to enable HIP VMM (VMM: yes), logs:\n%s", logBuf.String())
	}
	if _, gotVRAM := runner.MemorySize(); gotVRAM == 0 {
		t.Fatalf("expected memoryParsingWriter to capture live ROCm0 VRAM buffers, logs:\n%s", logBuf.String())
	}

	// Exercise real GPU forward-pass compute (verifying ROCm 10.2 + HIP VMM ggml_cuda_pool_vmm execution!)
	compBody := bytes.NewBufferString(`{"prompt":[0,1,2],"n_predict":4,"temperature":0}`)
	compResp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/completion", port), "application/json", compBody)
	if err != nil {
		t.Fatalf("live VMM completion failed: %v", err)
	}
	_ = compResp.Body.Close()
	if compResp.StatusCode != http.StatusOK {
		t.Fatalf("live VMM completion HTTP %d\nlogs:\n%s", compResp.StatusCode, logBuf.String())
	}

	// 3. Verify runtime GGML_HIP_VMM=0 guard cleanly switches device pool back to VMM: no (ggml_cuda_pool_leg)
	// without recompiling, matching the automatic runtime fallback applied to RDNA4 (gfx12xx) and AMD APUs.
	noVMMCmd := exec.Command(serverBin, "--verbose", "--list-devices")
	noVMMCmd.Env = append(slices.Clone(listCmd.Env), "GGML_HIP_VMM=0")
	noVMMOut, err := noVMMCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("GGML_HIP_VMM=0 --list-devices failed: %v (%s)", err, string(noVMMOut))
	}
	if !strings.Contains(string(noVMMOut), "VMM: no") {
		t.Fatalf("expected GGML_HIP_VMM=0 to force runtime fallback to VMM: no, got:\n%s", string(noVMMOut))
	}
}

func writeDeterministicSizedLlamaGGUF(t *testing.T, nLayer, nEmbd, nHead, nFF, nCtxTrain int) string {
	t.Helper()
	const nVocab = 64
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
			// Small deterministic non-zero float in [-0.02, 0.02] so forward passes depend on real weight bytes.
			val := (float32(int32(state>>16)-32768) / 32768.0) * 0.02
			if len(dims) == 1 {
				val = 1.0
			}
			u := math.Float32bits(val)
			buf[i*4+0] = byte(u)
			buf[i*4+1] = byte(u >> 8)
			buf[i*4+2] = byte(u >> 16)
			buf[i*4+3] = byte(u >> 24)
		}
		return &gguftest.Tensor{
			Name:     name,
			Type:     gguf.TensorTypeF32,
			Shape:    shape,
			WriterTo: bytes.NewReader(buf),
		}
	}
	toks := make([]string, nVocab)
	scores := make([]float32, nVocab)
	tokTypes := make([]int32, nVocab)
	for i := range nVocab {
		toks[i] = "t" + strconv.Itoa(i)
		tokTypes[i] = 1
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
	path, _ := writeTestGGUF(t, gguftest.KV{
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
		"tokenizer.ggml.bos_token_id":            uint32(0),
		"tokenizer.ggml.eos_token_id":            uint32(1),
	}, tensors)
	return path
}

func TestLlamaServerVMMVirtualizationEndToEndOnGPU(t *testing.T) {
	serverBin := filepath.Join("..", "build", "lib", "ollama", "llama-server")
	rocmDir := filepath.Join("..", "build", "lib", "ollama", "rocm_v7_2")
	hipBackend := filepath.Join(rocmDir, "libggml-hip.so")
	if _, err := os.Stat(serverBin); err != nil {
		t.Skip("compiled build/lib/ollama/llama-server not present")
	}
	if _, err := os.Stat(hipBackend); err != nil {
		t.Skip("compiled build/lib/ollama/rocm_v7_2/libggml-hip.so not present")
	}

	baseDir := filepath.Dir(serverBin)
	if vramTotFiles, _ := filepath.Glob("/sys/class/drm/card*/device/mem_info_vram_total"); len(vramTotFiles) > 0 {
		for _, totPath := range vramTotFiles {
			usedPath := filepath.Join(filepath.Dir(totPath), "mem_info_vram_used")
			tb, errT := os.ReadFile(totPath)
			ub, errU := os.ReadFile(usedPath)
			if errT == nil && errU == nil {
				tot, e1 := strconv.ParseUint(strings.TrimSpace(string(tb)), 10, 64)
				used, e2 := strconv.ParseUint(strings.TrimSpace(string(ub)), 10, 64)
				if e1 == nil && e2 == nil && tot > 0 && (tot <= used || tot-used < 768*1024*1024) {
					t.Skipf("skipping live VMM slab-expansion test while external GPU workload leaves <768 MiB free (%d MiB free)", (tot-min(tot, used))/(1024*1024))
				}
			}
		}
	}
	ldPath := strings.Join([]string{baseDir, rocmDir, "/opt/rocm/lib", "/opt/rocm/lib/rocm_sysdeps/lib"}, ":")
	env := append(os.Environ(),
		"LD_LIBRARY_PATH="+ldPath,
		"GGML_BACKEND_PATH="+hipBackend,
	)

	// ~28 MiB of deterministic non-zero weights (4 layers, nEmbd=512, nFF=1536 -> >12 x 2 MiB VMM pages)
	// and -c 32768 (128 MiB virtual f16 KV -> 8 tensors x 16 MiB each, while initial demand-mapped KV is 8 x 2 MiB = 16 MiB!).
	ggufPath := writeDeterministicSizedLlamaGGUF(t, 4, 512, 8, 1536, 65536)

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	var logBuf lockedTestBuffer
	ctxSrv, cancelSrv := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancelSrv()
	cmd := exec.CommandContext(ctxSrv, serverBin,
		"--model", ggufPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--no-webui",
		"--offline",
		"-c", "32768",
		"-np", "2",
		"--kv-unified",
		"-fa", "on",
		"-ngl", "all",
		"--mmproj-lazy",
	)
	cmd.Env = env
	cmd.Stdout = &logBuf
	cmd.Stderr = &logBuf
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	waitCh := make(chan error, 1)
	go func() {
		defer close(waitCh)
		waitCh <- cmd.Wait()
	}()
	defer func() {
		_ = cmd.Process.Kill()
		<-waitCh
	}()

	healthURL := fmt.Sprintf("http://127.0.0.1:%d/health", port)
	ready := false
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		select {
		case wErr := <-waitCh:
			t.Fatalf("llama-server exited early (%v):\n%s", wErr, logBuf.String())
		default:
		}
		resp, hErr := http.Get(healthURL)
		if hErr == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !ready {
		t.Fatalf("llama-server failed to become ready:\n%s", logBuf.String())
	}

	runner := &llamaServerRunner{port: port}
	st0, ok := runner.FetchVRAMStatus(t.Context())
	if !ok {
		t.Fatalf("FetchVRAMStatus failed on live server:\n%s", logBuf.String())
	}
	if !st0.VMMSupported || !st0.KVVMM || !st0.WeightsVMM {
		t.Fatalf("expected VMM active for KV and weights, got %+v\nlogs:\n%s", st0, logBuf.String())
	}
	if st0.KVMappedBytes >= st0.KVVirtualBytes {
		t.Fatalf("expected demand-paged KV mapped (%d) < virtual (%d), got %+v", st0.KVMappedBytes, st0.KVVirtualBytes, st0)
	}
	if m := deviceFreeRegex.FindStringSubmatch(logBuf.String()); len(m) == 3 {
		if freeMiB, err := strconv.ParseUint(m[2], 10, 64); err == nil && freeMiB < 512 {
			t.Skipf("skipping VMM slab-expansion assertion while external workload occupies GPU (%d MiB free < 512 MiB)", freeMiB)
		}
	}

	runGreedyCompletion := func(promptTokens []int) string {
		bodyMap := map[string]any{
			"prompt":      promptTokens,
			"n_predict":   6,
			"temperature": 0,
			"seed":        42,
		}
		b, _ := json.Marshal(bodyMap)
		resp, cErr := http.Post(fmt.Sprintf("http://127.0.0.1:%d/completion", port), "application/json", bytes.NewReader(b))
		if cErr != nil {
			t.Fatalf("completion failed: %v\nlogs:\n%s", cErr, logBuf.String())
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("completion HTTP %d: %s\nlogs:\n%s", resp.StatusCode, string(raw), logBuf.String())
		}
		var parsed struct {
			Content string `json:"content"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil {
			t.Fatalf("decode completion: %v (%s)", err, string(raw))
		}
		return parsed.Content
	}

	// 1. Baseline greedy output + dynamic KV slab growth on a 3000-token prompt (> 1 x 2 MiB slab per tensor!).
	longPrompt := make([]int, 3000)
	for i := range longPrompt {
		longPrompt[i] = (i % 60) + 2
	}
	baselineOut := runGreedyCompletion(longPrompt)
	stAfterLong, ok := runner.FetchVRAMStatus(t.Context())
	if !ok || stAfterLong.KVMappedBytes <= st0.KVMappedBytes {
		t.Fatalf("expected 3000-token prompt to demand-map additional VMM KV slabs: before=%d after=%d", st0.KVMappedBytes, stAfterLong.KVMappedBytes)
	}

	// 2. Trim idle KV slabs back down via POST /internal/vram/trim.
	trimRes, err := runner.TrimVRAM(t.Context(), VRAMTrimRequest{KV: true, MMProj: true, RS: true})
	if err != nil {
		t.Fatalf("TrimVRAM failed: %v", err)
	}
	if trimRes.FreedKVBytes == 0 || trimRes.Status.KVMappedBytes >= stAfterLong.KVMappedBytes {
		t.Fatalf("expected TrimVRAM to unmap freed VMM KV slabs: before=%d trimRes=%+v", stAfterLong.KVMappedBytes, trimRes)
	}

	// 3. Park >= 8 MiB of read-only GPU model weight tail slabs (0 B PCIe write!), verify status,
	// then run the exact same greedy completion to verify automatic Host-RAM mmap/sidecar unpark produces bit-identical output!
	parkRes, err := runner.ParkWeights(t.Context(), 8<<20)
	if err != nil {
		t.Fatalf("ParkWeights failed: %v", err)
	}
	if parkRes.FreedBytes < 8<<20 || parkRes.Status.WeightsParkedBytes < 8<<20 {
		t.Fatalf("expected ParkWeights to unmap >= 8 MiB of weight pages, got %+v", parkRes)
	}

	afterUnparkOut := runGreedyCompletion(longPrompt)
	if afterUnparkOut != baselineOut {
		t.Fatalf("greedy output after VMM weight park+auto-unpark = %q, want bit-identical %q", afterUnparkOut, baselineOut)
	}
	stFinal, ok := runner.FetchVRAMStatus(t.Context())
	if !ok || stFinal.WeightsParkedBytes != 0 {
		t.Fatalf("expected weights fully unparked after completion, got %+v", stFinal)
	}
}

func TestLlamaServerPausedVRAMSwapToL2AndNoThrash(t *testing.T) {
	serverBin := filepath.Join("..", "build", "lib", "ollama", "llama-server")
	if _, err := os.Stat(serverBin); err != nil {
		t.Skip("compiled build/lib/ollama/llama-server not present")
	}

	ggufPath := writeMinimalExecutableLlamaGGUF(t)
	l2Dir := t.TempDir()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer cancel()

	// Configure a 4352-token paged KV pool across 2 slots with Host-RAM L2 enabled AND speculative
	// decoding (--spec-type ngram-simple --draft-max 4) active so spec_i_batch is exercised under pressure.
	// Two concurrent requests each with 96 prompt tokens + 2300 generated tokens (2396 tokens each)
	// pass initial 2048-capped admission simultaneously (2 * (96 + 2048) = 4288 <= 4352), then collide
	// mid-generation at 4792 > 4352 tokens.
	var logBuf lockedTestBuffer
	cmd := exec.CommandContext(ctx, serverBin,
		"--model", ggufPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--no-webui",
		"--offline",
		"-t", "2",
		"--fit", "off",
		"-c", "4480",
		"-np", "2",
		"-b", "8",
		"-ub", "8",
		"--kv-unified",
		"--spec-type", "ngram-simple",
		"--mmproj", filepath.Join(l2Dir, "lazy-placeholder-mmproj.gguf"),
		"--mmproj-lazy",
	)
	baseDir := filepath.Dir(serverBin)
	cmd.Env = append(os.Environ(),
		"LD_LIBRARY_PATH="+baseDir,
		"OLLAMA_HOST_KV_CACHE_DIR="+l2Dir,
		"OLLAMA_HOST_KV_CACHE_BYTES="+strconv.FormatUint(64<<20, 10),
	)
	cmd.Stdout = &logBuf
	cmd.Stderr = &logBuf
	if err := cmd.Start(); err != nil {
		t.Fatalf("start llama-server: %v", err)
	}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})

	ready := false
	for range 150 {
		resp, hErr := http.Get(fmt.Sprintf("http://127.0.0.1:%d/health", port))
		if hErr == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !ready {
		t.Fatalf("llama-server failed to become ready:\n%s", logBuf.String())
	}

	promptA := make([]int, 96)
	promptB := make([]int, 96)
	for i := range 96 {
		promptA[i] = (i % 10) + 2
		promptB[i] = ((i + 5) % 10) + 2
	}

	sendCompletion := func(prompt []int, nPred int) (int, string, int) {
		body, _ := json.Marshal(map[string]any{
			"prompt":      prompt,
			"n_predict":   nPred,
			"ignore_eos":  true,
			"temperature": 0,
			"seed":        42,
		})
		resp, reqErr := http.Post(fmt.Sprintf("http://127.0.0.1:%d/completion", port), "application/json", bytes.NewReader(body))
		if reqErr != nil {
			return 0, reqErr.Error(), 0
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		var parsed struct {
			Content         string `json:"content"`
			TokensPredicted int    `json:"tokens_predicted"`
		}
		_ = json.Unmarshal(raw, &parsed)
		if resp.StatusCode != http.StatusOK {
			return resp.StatusCode, string(raw), 0
		}
		return resp.StatusCode, parsed.Content, parsed.TokensPredicted
	}

	// First capture single-request deterministic baseline for promptB when running completely alone.
	codeBase, baselineB, nBase := sendCompletion(promptB, 2300)
	if codeBase != http.StatusOK || nBase != 2300 {
		t.Fatalf("baseline promptB failed: HTTP %d n=%d body=%q\nlogs:\n%s", codeBase, nBase, baselineB, logBuf.String())
	}

	// Clear idle slots via /internal/vram/trim so concurrent run starts cleanly.
	runner := &llamaServerRunner{port: port}
	_, _ = runner.TrimVRAM(ctx, VRAMTrimRequest{KV: true, RS: true})

	type res struct {
		code    int
		content string
		nPred   int
	}
	resA := make(chan res, 1)
	resB := make(chan res, 1)

	go func() {
		c, s, n := sendCompletion(promptA, 2300)
		resA <- res{c, s, n}
	}()
	// Stagger B by 25ms so A is deterministically the older Anchor task and B is the younger paused task.
	time.Sleep(25 * time.Millisecond)
	go func() {
		c, s, n := sendCompletion(promptB, 2300)
		resB <- res{c, s, n}
	}()

	gotA := <-resA
	gotB := <-resB

	if gotA.code != http.StatusOK || gotA.nPred != 2300 {
		t.Fatalf("Anchor request A failed under concurrent KV+spec pressure: HTTP %d n=%d body=%q\nlogs:\n%s",
			gotA.code, gotA.nPred, gotA.content, logBuf.String())
	}
	if gotB.code != http.StatusOK || gotB.nPred != 2300 {
		t.Fatalf("Younger request B failed instead of pausing to Host-RAM L2 and resuming: HTTP %d n=%d body=%q\nlogs:\n%s",
			gotB.code, gotB.nPred, gotB.content, logBuf.String())
	}
	if gotB.content != baselineB {
		t.Fatalf("paused+resumed request B output diverged from deterministic baseline!\ngot len=%d vs want len=%d",
			len(gotB.content), len(baselineB))
	}

	logs := logBuf.String()
	if strings.Contains(logs, "speculative batch index") {
		t.Fatalf("unexpected speculative sub-batch exception in logs:\n%s", logs)
	}
	pauseCount := strings.Count(logs, "pausing youngest active slot")
	if pauseCount == 0 || pauseCount > 2 {
		t.Fatalf("expected thrash-free single pause to Host-RAM L2 (1..2 pauses, not ping-pong loop), got pauseCount=%d\nlogs:\n%s", pauseCount, logs)
	}

	// Also exercise streaming (`stream: true`) prompt-prefill pause/resume: while Anchor holds 2396 tokens,
	// send a streaming request with a 2200-token prompt (batch size 8 -> multi-chunk prompt prefill collides
	// at ~2100 prompt tokens before generation starts!) and verify HTTP 200, zero `data: null` SSE frames,
	// and complete streamed generation after resume.
	_, _ = runner.TrimVRAM(ctx, VRAMTrimRequest{KV: true, RS: true})
	bigStreamPrompt := make([]int, 2200)
	for i := range bigStreamPrompt {
		bigStreamPrompt[i] = ((i + 3) % 10) + 2
	}
	resAnchor2 := make(chan res, 1)
	go func() {
		c, s, n := sendCompletion(promptA, 2300)
		resAnchor2 <- res{c, s, n}
	}()
	time.Sleep(25 * time.Millisecond)

	streamBody, _ := json.Marshal(map[string]any{
		"prompt":      bigStreamPrompt,
		"n_predict":   24,
		"ignore_eos":  true,
		"stream":      true,
		"temperature": 0,
		"seed":        42,
	})
	sResp, sErr := http.Post(fmt.Sprintf("http://127.0.0.1:%d/completion", port), "application/json", bytes.NewReader(streamBody))
	if sErr != nil {
		t.Fatalf("streaming completion failed: %v", sErr)
	}
	sRaw, _ := io.ReadAll(sResp.Body)
	_ = sResp.Body.Close()
	gotAnchor2 := <-resAnchor2
	if gotAnchor2.code != http.StatusOK || gotAnchor2.nPred != 2300 {
		t.Fatalf("Anchor2 failed during streaming prefill pause test: HTTP %d n=%d", gotAnchor2.code, gotAnchor2.nPred)
	}
	if sResp.StatusCode != http.StatusOK {
		t.Fatalf("streaming paused-prefill request HTTP %d: %s\nlogs:\n%s", sResp.StatusCode, string(sRaw), logBuf.String())
	}
	sseText := string(sRaw)
	if strings.Contains(sseText, "data: null") {
		t.Fatalf("streaming paused-prefill request emitted duplicate is_begin 'data: null' SSE frame:\n%s", sseText)
	}
	if !strings.Contains(sseText, `"stop":true`) {
		t.Fatalf("streaming paused-prefill request missing final stop:true SSE event:\n%s", sseText)
	}
}

func TestLlamaServerL2NearFullNoRequestStall(t *testing.T) {
	serverBin := filepath.Join("..", "build", "lib", "ollama", "llama-server")
	if _, err := os.Stat(serverBin); err != nil {
		t.Skip("compiled build/lib/ollama/llama-server not present")
	}

	ggufPath := writeMinimalExecutableLlamaGGUF(t)
	// Pre-populate L2 directory at ~92.2% of maxBytes (295 MiB / 320 MiB) with 5,000 .l2kv files
	// (using one sparse file so test setup uses ~0 physical RAM) to exercise the >90% near-full
	// steady state where production consolidation commits stalled slot.release() in enqueue_write.
	const maxBytes = uint64(320 << 20)
	var l2Dir string
	if st, err := os.Stat("/dev/shm"); err == nil && st.IsDir() && filesystemHasCapacity("/dev/shm", 2*maxBytes) {
		if shmDir, mkErr := os.MkdirTemp("/dev/shm", "ollama-l2-stall-repro-*"); mkErr == nil {
			l2Dir = shmDir
			t.Cleanup(func() {
				_ = os.RemoveAll(shmDir)
			})
		}
	}
	if l2Dir == "" {
		l2Dir = t.TempDir()
	}

	const seedFiles = 5000
	oldTime := time.Now().Add(-10 * time.Minute)
	for i := range seedFiles {
		p := filepath.Join(l2Dir, fmt.Sprintf("blk_%016x_r0of1_p%016x.l2kv", uint64(i+1), uint64(i+1)))
		f, fErr := os.Create(p)
		if fErr != nil {
			t.Fatalf("create seed l2 file: %v", fErr)
		}
		if i == 0 {
			if tErr := f.Truncate(295 << 20); tErr != nil {
				_ = f.Close()
				t.Fatalf("truncate sparse seed file: %v", tErr)
			}
		} else {
			if _, wErr := f.Write([]byte{1}); wErr != nil {
				_ = f.Close()
				t.Fatalf("write seed l2 file: %v", wErr)
			}
		}
		if cErr := f.Close(); cErr != nil {
			t.Fatalf("close seed l2 file: %v", cErr)
		}
		_ = os.Chtimes(p, oldTime, oldTime)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 45*time.Second)
	defer cancel()

	var logBuf lockedTestBuffer
	cmd := exec.CommandContext(ctx, serverBin,
		"--model", ggufPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--no-webui",
		"--offline",
		"-t", "2",
		"--fit", "off",
		"-c", "8192",
		"-np", "2",
		"-b", "2048",
		"-ub", "512",
		"--kv-unified",
	)
	baseDir := filepath.Dir(serverBin)
	cmd.Env = append(os.Environ(),
		"LD_LIBRARY_PATH="+baseDir,
		"OLLAMA_HOST_KV_CACHE_DIR="+l2Dir,
		"OLLAMA_HOST_KV_CACHE_BYTES="+strconv.FormatUint(maxBytes, 10),
	)
	cmd.Stdout = &logBuf
	cmd.Stderr = &logBuf
	if err := cmd.Start(); err != nil {
		t.Fatalf("start llama-server: %v", err)
	}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})

	ready := false
	for range 150 {
		resp, hErr := http.Get(fmt.Sprintf("http://127.0.0.1:%d/health", port))
		if hErr == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if !ready {
		t.Fatalf("llama-server failed to become ready:\n%s", logBuf.String())
	}

	httpCli := &http.Client{Timeout: 4 * time.Second}
	sendReq := func(prompt []int, nPred int) (time.Duration, error) {
		body, _ := json.Marshal(map[string]any{
			"prompt":       prompt,
			"n_predict":    nPred,
			"ignore_eos":   true,
			"cache_prompt": true,
			"temperature":  0,
			"seed":         42,
		})
		t0 := time.Now()
		resp, rErr := httpCli.Post(fmt.Sprintf("http://127.0.0.1:%d/completion", port), "application/json", bytes.NewReader(body))
		if rErr != nil {
			return time.Since(t0), rErr
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			return time.Since(t0), fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(raw))
		}
		return time.Since(t0), nil
	}

	shortPrompt := []int{2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3}
	// Warm up one short forward pass so one-time GPU BLAS library initialization is excluded from per-request stall timing.
	if _, wErr := sendReq(shortPrompt, 1); wErr != nil {
		t.Fatalf("warmup request failed: %v\nlogs:\n%s", wErr, logBuf.String())
	}

	// Commit 32 distinct 2304-token sequences (32 * 144 = 4608 16-token blocks > 4096 L2 queue depth),
	// crossing 92.2% -> >100% L2 budget and immediately following each with the next request so any
	// main-thread block inside slot.release() -> slot_radix_commit -> enqueue_write stalls the next request.
	for reqIdx := range 32 {
		prompt := make([]int, 2304)
		// Encode reqIdx in leading tokens (< nVocab=16) so every 16-token prefix hash chain is distinct.
		prompt[0] = (reqIdx % 10) + 2
		prompt[1] = ((reqIdx / 10) % 10) + 2
		for i := 2; i < len(prompt); i++ {
			prompt[i] = ((i + reqIdx) % 10) + 2
		}
		dur, rErr := sendReq(prompt, 1)
		if rErr != nil {
			t.Fatalf("request %d stalled or failed after %v (main thread blocked in L2 commit): %v", reqIdx, dur, rErr)
		}
		if dur > 1500*time.Millisecond {
			t.Fatalf("request %d took %v (want <= 1.5s without L2 directory-scan / queue-full stall)", reqIdx, dur)
		}
	}

	shortDur, shortErr := sendReq(shortPrompt, 2)
	if shortErr != nil || shortDur > 1*time.Second {
		t.Fatalf("follow-up short request stalled: dur=%v err=%v", shortDur, shortErr)
	}

	runner := &llamaServerRunner{port: port}
	var kvStats KVPagedStats
	for range 100 {
		st, ok := runner.FetchKVPagedStats(ctx)
		if ok {
			kvStats = st
			if kvStats.L2WriteBlocks >= 4000 && kvStats.L2CachedBytes <= maxBytes {
				break
			}
		}
		time.Sleep(30 * time.Millisecond)
	}
	if !kvStats.L2Enabled {
		t.Fatalf("expected Host-RAM L2 store enabled, got %+v", kvStats)
	}
	if kvStats.L2WriteBlocks < 4000 {
		t.Fatalf("expected >= 4000 Host-RAM L2 blocks persisted without stall, got %+v", kvStats)
	}
	if kvStats.L2CachedBytes > maxBytes {
		t.Fatalf("expected L2 LRU budget <= %d bytes after near-full commits, got %d", maxBytes, kvStats.L2CachedBytes)
	}

	// Verify evicted/unlinked .l2kv blocks are NOT poisoned by stale dedup signatures:
	// clear L2 files on disk (simulating sibling-replica LRU eviction), re-run an older sequence
	// already evicted from GPU Radix so it re-commits to L2, overflow GPU Radix, and verify L2HitTokens advances.
	entries, dErr := os.ReadDir(l2Dir)
	if dErr != nil {
		t.Fatalf("readdir l2Dir: %v", dErr)
	}
	for _, ent := range entries {
		if strings.HasSuffix(ent.Name(), ".l2kv") {
			_ = os.Remove(filepath.Join(l2Dir, ent.Name()))
		}
	}
	// reqIdx == 0 was evicted from the 8192-token GPU Radix cache by requests 1..31, AND its .l2kv files
	// were just unlinked above. Re-running its 256-token prefix must NOT be suppressed by stale written_sigs.
	recommitPrompt := make([]int, 256)
	recommitPrompt[0] = 2
	recommitPrompt[1] = 2
	for i := 2; i < len(recommitPrompt); i++ {
		recommitPrompt[i] = (i % 10) + 2
	}
	if _, rErr := sendReq(recommitPrompt, 1); rErr != nil {
		t.Fatalf("recommit request failed: %v", rErr)
	}
	prevWrites := kvStats.L2WriteBlocks
	prevHits := kvStats.L2HitTokens
	for range 100 {
		st, ok := runner.FetchKVPagedStats(ctx)
		if ok && st.L2WriteBlocks > prevWrites {
			kvStats = st
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if kvStats.L2WriteBlocks <= prevWrites {
		t.Fatalf("expected evicted L2 blocks to be re-persisted (prevWrites=%d, now=%d)", prevWrites, kvStats.L2WriteBlocks)
	}
	// Overflow the 8192-token GPU Radix pool with 4 x 2304 = 9216 distinct tokens so recommitPrompt
	// is evicted from GPU VRAM and must be restored from Host-RAM L2 on the next call.
	for evIdx := 40; evIdx < 44; evIdx++ {
		evPrompt := make([]int, 2304)
		evPrompt[0] = (evIdx % 10) + 2
		evPrompt[1] = ((evIdx / 10) % 10) + 2
		for i := 2; i < len(evPrompt); i++ {
			evPrompt[i] = ((i + evIdx) % 10) + 2
		}
		if _, rErr := sendReq(evPrompt, 1); rErr != nil {
			t.Fatalf("eviction request %d failed: %v", evIdx, rErr)
		}
	}
	if _, rErr := sendReq(recommitPrompt, 1); rErr != nil {
		t.Fatalf("restore-after-recommit request failed: %v", rErr)
	}
	stAfter, okAfter := runner.FetchKVPagedStats(ctx)
	if !okAfter || stAfter.L2HitTokens <= prevHits {
		t.Fatalf("expected L2HitTokens > %d after re-persisting evicted blocks, got %+v", prevHits, stAfter)
	}
}
