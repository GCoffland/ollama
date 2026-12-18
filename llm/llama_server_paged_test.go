package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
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
