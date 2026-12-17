package llm

import (
	"bytes"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
)

func boolPtr(v bool) *bool { return &v }

func TestResolveMultiGPUSplitModeAndCLIArgs(t *testing.T) {
	t.Setenv("GGML_CUDA_DEVICES", "")

	gpu0 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "0", Library: "ROCm"},
		Name:        "ROCm0",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  32 * format.GibiByte,
	}
	gpu1 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "1", Library: "ROCm"},
		Name:        "ROCm1",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  32 * format.GibiByte,
	}
	gpu2 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "2", Library: "ROCm"},
		Name:        "ROCm2",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  32 * format.GibiByte,
	}
	gpu3 := ml.DeviceInfo{
		DeviceID:    ml.DeviceID{ID: "3", Library: "ROCm"},
		Name:        "ROCm3",
		TotalMemory: 32 * format.GibiByte,
		FreeMemory:  32 * format.GibiByte,
	}

	// 1. Single GPU keeps independent DP replica mode ("single")
	if got := ResolveMultiGPUSplitMode("auto", "qwen35", false, []ml.DeviceInfo{gpu0}, false, true); got != "single" {
		t.Fatalf("1-GPU split mode = %q, want single", got)
	}

	// 2. 4x homogeneous discrete GPUs in "auto" mode -> "tp"
	fourGPUs := []ml.DeviceInfo{gpu0, gpu1, gpu2, gpu3}
	if got := ResolveMultiGPUSplitMode("auto", "qwen35", false, fourGPUs, false, true); got != "tp" {
		t.Fatalf("4-GPU auto qwen35 split mode = %q, want tp", got)
	}

	launchTP := llamaServerLaunchConfig{
		modelPath:    "/tmp/qwen38-70b.gguf",
		modelArch:    "qwen35",
		modelLayers:  65,
		opts:         api.Options{Runner: api.Runner{NumCtx: 8192, NumGPU: -1}},
		numParallel:  16,
		kvPoolTokens: 8192,
		kvCacheType:  "q8_0",
		config:       LlamaServerConfig{GPUOnly: true, SplitMode: "auto"},
		gpus:         fourGPUs,
	}
	argsTP := buildLlamaServerCLIParams(launchTP, 18081)
	smIdx := slices.Index(argsTP, "--split-mode")
	if smIdx < 0 || smIdx+1 >= len(argsTP) || argsTP[smIdx+1] != "tensor" {
		t.Fatalf("expected --split-mode tensor in CLI args, got %v", argsTP)
	}
	faIdx := slices.Index(argsTP, "-fa")
	if faIdx < 0 || faIdx+1 >= len(argsTP) || argsTP[faIdx+1] != "on" {
		t.Fatalf("expected -fa on for tensor parallelism, got %v", argsTP)
	}

	// 3. Explicit "layer" mode -> --split-mode layer
	launchLayer := launchTP
	launchLayer.config.SplitMode = "layer"
	argsLayer := buildLlamaServerCLIParams(launchLayer, 18082)
	smIdx = slices.Index(argsLayer, "--split-mode")
	if smIdx < 0 || smIdx+1 >= len(argsLayer) || argsLayer[smIdx+1] != "layer" {
		t.Fatalf("expected --split-mode layer in CLI args, got %v", argsLayer)
	}

	// 4. Non-P2P GPUs in "auto" mode fall back to "layer", while explicit "tp" overrides to "tp"
	noP2PGPU0 := gpu0
	noP2PGPU0.P2PCapable = boolPtr(false)
	noP2PPair := []ml.DeviceInfo{noP2PGPU0, gpu1}
	if got := ResolveMultiGPUSplitMode("auto", "qwen2", false, noP2PPair, false, true); got != "layer" {
		t.Fatalf("non-P2P auto split mode = %q, want layer", got)
	}
	if got := ResolveMultiGPUSplitMode("tp", "qwen2", false, noP2PPair, false, true); got != "tp" {
		t.Fatalf("explicit tp split mode = %q, want tp", got)
	}

	// 5. Unsupported TP architecture or Hadamard weights or partial CPU offload -> graceful fallback to "layer"
	if got := ResolveMultiGPUSplitMode("tp", "mamba2", false, fourGPUs, false, true); got != "layer" {
		t.Fatalf("unsupported arch mamba2 split mode = %q, want layer", got)
	}
	if got := ResolveMultiGPUSplitMode("tp", "qwen35", true, fourGPUs, false, true); got != "layer" {
		t.Fatalf("hadamard split mode = %q, want layer", got)
	}
	if got := ResolveMultiGPUSplitMode("auto", "qwen35", false, fourGPUs, false, false); got != "layer" {
		t.Fatalf("partial CPU offload split mode = %q, want layer", got)
	}
}

func TestMetaBackendMemoryParsingPerGPU(t *testing.T) {
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, Name: "ROCm0"},
		{DeviceID: ml.DeviceID{ID: "1", Library: "ROCm"}, Name: "ROCm1"},
		{DeviceID: ml.DeviceID{ID: "2", Library: "ROCm"}, Name: "ROCm2"},
		{DeviceID: ml.DeviceID{ID: "3", Library: "ROCm"}, Name: "ROCm3"},
	}
	runner := &llamaServerRunner{
		gpus:             gpus,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
	}
	var sink bytes.Buffer
	mw := &memoryParsingWriter{inner: &sink, runner: runner}

	logs := "" +
		"llama_model_loader:  Meta(ROCm0,ROCm1,ROCm2,ROCm3) model buffer size = 16000.00 MiB\n" +
		"llama_kv_cache:      Meta(ROCm0,ROCm1,ROCm2,ROCm3) KV buffer size =  2000.00 MiB\n" +
		"sched_reserve:       Meta(ROCm0,ROCm1,ROCm2,ROCm3) compute buffer size =   400.00 MiB\n" +
		"sched_reserve:       Meta(ROCm_Host,ROCm_Host,ROCm_Host,ROCm_Host) compute buffer size =    64.00 MiB\n"
	if _, err := mw.Write([]byte(logs)); err != nil {
		t.Fatal(err)
	}

	if isGPUBuffer("Meta(ROCm_Host,ROCm_Host,ROCm_Host,ROCm_Host)") {
		t.Fatalf("expected Meta(ROCm_Host,...) to be classified as non-GPU host memory")
	}

	// Total GPU VRAM = 16000 + 2000 + 400 = 18400 MiB => 4600 MiB per TP rank
	wantPerGPU := uint64(4600) * format.MebiByte
	for i, g := range gpus {
		got := runner.VRAMByGPU(g.DeviceID)
		if got != wantPerGPU {
			t.Fatalf("GPU %d VRAMByGPU = %d, want %d", i, got, wantPerGPU)
		}
	}
}
