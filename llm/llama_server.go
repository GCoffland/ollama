// llama_server.go wraps the llama-server binary as a subprocess
//
// Ollama uses two chat paths with llama-server. Models with explicit Ollama
// renderers/parsers, Harmony handling, MLX, or an enabled Go TEMPLATE layer
// still render prompts in Go and call /completion. Other GGUF chat models use
// llama-server's chat_template handling through /v1/chat/completions.
//
// For structured output, a JSON schema is passed to llama-server via its
// json_schema field and the "json" format as a builtin grammar via the grammar
// field. A format that applies after a response's thinking is sent as a
// grammar built around the GBNF llama-server itself derives from the schema.
//
// llama-server auto-detects GPU layers (-ngl), thread count (-t), and flash
// attention (--flash-attn).
package llm

import (
	"bufio"
	"bytes"
	"container/list"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"log/slog"
	"math"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/image/webp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

var grammarJSON = `
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::=
  "{" ws (
         string ":" ws value
    ("," ws string ":" ws value)*
  )? ws "}"
array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? ws "]"
string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) # escapes
  )* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
# Optional space: by convention, applied in this grammar after literal chars when allowed
ws ::= ([ \t\n] ws)?
`

// DefaultEmbeddingNumBatch is the default NumBatch used for embedding models
// when neither the model nor the request specifies num_batch.
const (
	DefaultEmbeddingNumBatch             = 2048
	openEndedGenerationContextMultiplier = 10
)

const (
	llamaArgFitTargetEnv = "LLAMA_ARG_FIT_TARGET"
	bytesPerMiB          = 1 << 20

	// mmprojOffloadHeadroom leaves 1 GiB for backend buffers beyond projector weights.
	mmprojOffloadHeadroom = 1 << 30
)

// LlamaServerBatch resolves the batch size and extra memory allowance used
// when deciding whether to load a model alongside other models.
func LlamaServerBatch(f *gguf.Model, opts api.Options, completion bool) (int, uint64) {
	batch := opts.NumBatch
	// These decision heads read the whole prompt without a KV cache, so the
	// physical batch must hold the entire effective context.
	wholePrompt := f.KV().Uint("decision.block_count") > 0
	if wholePrompt {
		batch = opts.NumCtx
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 {
			batch = min(batch, trainCtx)
		}
	}
	if !completion && !wholePrompt {
		return batch, 0
	}
	return batch, LlamaServerBatchMemory(batch)
}

// LlamaServerBatchMemory is the conservative extra memory allowance for a
// generation or whole-prompt decision batch above the default batch size.
func LlamaServerBatchMemory(batch int) uint64 {
	switch {
	case batch >= 2048:
		return 2 << 30
	case batch >= 1024:
		return 768 << 20
	default:
		return 0
	}
}

func boundedNumPredict(numPredict, numCtx int) int {
	if numCtx <= 0 {
		return numPredict
	}
	// Ollama's default num_predict=-1 means "generate until a stop condition".
	// llama-server still needs a finite request budget, so keep open-ended
	// generations bounded while allowing several full context windows.
	limit := openEndedGenerationContextMultiplier * numCtx
	if numPredict < 0 || numPredict > limit {
		return limit
	}
	return numPredict
}

// llamaServerRepeatLastN maps Ollama's repeat_last_n=-1 (the whole context)
// to the context size; llama-server rejects negative values.
func llamaServerRepeatLastN(repeatLastN, numCtx int) int {
	if repeatLastN < 0 {
		return numCtx
	}
	return repeatLastN
}

// llamaServerRunner wraps an upstream llama-server process and implements the LlamaServer interface.
// It communicates with llama-server over HTTP.
type llamaServerRunner struct {
	port               int
	cmd                *exec.Cmd
	done               chan struct{}
	doneErr            error
	client             *http.Client
	memoryMu           sync.RWMutex
	memTotal           uint64 // actual total buffer size parsed from llama-server logs (bytes)
	memGPU             uint64 // actual GPU buffer size parsed from llama-server logs (bytes)
	memModelFileBacked uint64 // model weight bytes whose buffers mirror the on-disk file (mmap views + direct device copies); excludes repacked copies like CPU_REPACK
	memCPUMappedModel  uint64 // model weight bytes in mmap-backed CPU buffers (e.g. CPU_Mapped), parsed from llama-server logs
	gpuLayers          uint64 // model layers loaded on GPU, parsed from llama-server logs
	gpuLayerOverflow   int    // number of GPU-selected layers partially overflowed to CPU
	fittedNumCtx            int    // C++ --fit gpu-only right-sized KV pool tokens, guarded by memoryMu
	fittedNumParallel       int    // C++ --fit gpu-only right-sized slot count, guarded by memoryMu
	authoritativeVRAMSynced bool   // true once /internal/vram/status has populated memory/layer fields, guarded by memoryMu
	vmmUnmappedDelta        uint64 // unmapped VMM KV/RS + parked weight bytes to add back in GetDeviceInfos, guarded by memoryMu
	status             *StatusWriter
	options            api.Options
	modelPath          string
	displayName        string
	replicaID          int
	startedLogged      atomic.Bool
	// mediaMarker must match the LLAMA_MEDIA_MARKER value passed to llama-server.
	// llama.cpp randomizes this by default; Ollama renders stable [img-N] markers
	// and rewrites them before forwarding the request.
	mediaMarker string

	// Per-device VRAM tracking, populated from llama-server log parsing.
	// Keys are device names from llama-server output (e.g., "CUDA0", "ROCm0", "MTL0").
	vramByDevice map[string]uint64

	// System-reported free VRAM per device at model load time, parsed from
	// "using device CUDA0 ... - 15221 MiB free" log lines. This reflects
	// real system state including external VRAM consumers (on platforms where
	// the GPU driver reports accurately). Keys match vramByDevice (e.g., "CUDA0").
	systemFreeAtLoad map[string]uint64

	// gpus is the list of GPU devices assigned to this runner at creation time,
	// used to map DeviceIDs to device names for VRAMByGPU lookups.
	gpus []ml.DeviceInfo

	metadata      *gguf.Model
	totalLayers   uint64 // maximum offloadable model layers
	loadStart     time.Time
	loadActivity  atomic.Int64
	loadTracking  atomic.Bool
	rawEmbeddings bool
	closeMu       sync.Mutex
	splitDirs     []string

	sem *semaphore.Weighted

	launch                  llamaServerLaunchConfig
	output                  *memoryParsingWriter
	mmprojOffloadOOMRetried bool
}

type llamaServerLaunchConfig struct {
	modelPath            string
	modelArch            string
	metadata             *gguf.Model
	draftType            string
	projectors           []string
	mmprojMemory         uint64
	modelLayers          uint64
	hasHadamard          bool
	adapters             []string
	opts                 api.Options
	numParallel          int
	kvPoolTokens         int
	kvCacheType          string
	embedding            bool
	decision             bool
	config               LlamaServerConfig
	gpus                 []ml.DeviceInfo
	gpuLibs              []string
	extraEnvs            map[string]string
	forceNoMMProjOffload bool
}

const PagedKVBlockSize = 16

// AlignPagedKVTokens rounds token capacity up to the 16-token physical page size.
func AlignPagedKVTokens(tokens int) int {
	if tokens <= PagedKVBlockSize {
		return PagedKVBlockSize
	}
	rem := tokens % PagedKVBlockSize
	if rem == 0 {
		return tokens
	}
	return tokens + (PagedKVBlockSize - rem)
}

// ParseKVVRAMBudgetBytes parses OLLAMA_KV_VRAM_BUDGET / admin kv_vram_budget:
//   - human bytes ("4GiB", "512MiB", "1073741824")
//   - fraction in (0, 1] of assigned GPUs' free VRAM ("0.5", "0.85")
//   - percentage in (0%, 100%] of assigned GPUs' free VRAM ("50%")
func ParseKVVRAMBudgetBytes(raw string, gpus []ml.DeviceInfo) (uint64, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, false
	}

	var totalFree uint64
	for _, g := range gpus {
		if strings.EqualFold(g.Library, "cpu") {
			continue
		}
		mem := g.FreeMemory
		if mem == 0 || (g.TotalMemory > 0 && g.TotalMemory < mem) {
			mem = g.TotalMemory
		}
		totalFree += mem
	}

	if strings.HasSuffix(s, "%") {
		pct, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(s, "%")), 64)
		if err != nil || pct <= 0 || pct > 100 || totalFree == 0 {
			return 0, false
		}
		return uint64(float64(totalFree) * (pct / 100.0)), true
	}

	// Fractional budget in (0.0, 1.0]
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		if f > 0 && f <= 1.0 {
			if totalFree == 0 {
				return 0, false
			}
			return uint64(float64(totalFree) * f), true
		}
		if f > 1.0 && !strings.ContainsAny(s, ".eE") {
			if n, err := strconv.ParseUint(s, 10, 64); err == nil && n > 0 {
				return n, true
			}
		}
		return 0, false
	}

	// Human byte string (KiB/KB, MiB/MB, GiB/GB, TiB/TB)
	lower := strings.ToLower(s)
	type suffixUnit struct {
		suf  string
		mult uint64
	}
	units := []suffixUnit{
		{"tib", 1024 * format.GibiByte},
		{"tb", 1000 * format.GigaByte},
		{"gib", format.GibiByte},
		{"gb", format.GigaByte},
		{"mib", format.MebiByte},
		{"mb", format.MegaByte},
		{"kib", format.KibiByte},
		{"kb", format.KiloByte},
		{"b", 1},
	}
	for _, u := range units {
		if strings.HasSuffix(lower, u.suf) {
			numPart := strings.TrimSpace(lower[:len(lower)-len(u.suf)])
			val, err := strconv.ParseFloat(numPart, 64)
			if err != nil || val <= 0 {
				return 0, false
			}
			return uint64(val * float64(u.mult)), true
		}
	}

	return 0, false
}

// classifyModelRecurrentLayers returns a per-trunk-layer boolean slice (length == BlockCount())
// marking which trunk layers use recurrent/linear-attention state instead of a per-token KV cache,
// matching llama.cpp's hparams.is_recr_impl loading rules (including llama-model-saver's
// attention.recurrent_layers array/scalar, zero-KV-head layer arrays, full_attention_interval,
// and qwen35/qwen35moe/qwen3next default interval=4).
func classifyModelRecurrentLayers(f *gguf.Model) []bool {
	if f == nil {
		return nil
	}
	layers := int(f.KV().BlockCount())
	if layers <= 0 {
		return nil
	}
	isRecr := make([]bool, layers)

	recKV := f.KV().KeyValue("attention.recurrent_layers")
	if recKV.Valid() {
		if bools := recKV.Bools(); len(bools) > 0 {
			for i := 0; i < min(len(bools), layers); i++ {
				isRecr[i] = bools[i]
			}
			return isRecr
		}
		if uints := recKV.Uints(); len(uints) > 0 {
			for i := 0; i < min(len(uints), layers); i++ {
				isRecr[i] = uints[i] != 0
			}
			return isRecr
		}
		if ints := recKV.Ints(); len(ints) > 0 {
			for i := 0; i < min(len(ints), layers); i++ {
				isRecr[i] = ints[i] != 0
			}
			return isRecr
		}
		if b, ok := recKV.Any().(bool); ok {
			for i := range isRecr {
				isRecr[i] = b
			}
			return isRecr
		}
	}

	if kvArr := f.KV().KeyValue("attention.head_count_kv").Uints(); len(kvArr) > 0 {
		hasZero := false
		for i := 0; i < min(len(kvArr), layers); i++ {
			if kvArr[i] == 0 {
				hasZero = true
				isRecr[i] = true
			}
		}
		if hasZero {
			return isRecr
		}
	}

	interval := int(f.KV().Uint("full_attention_interval"))
	if interval == 0 {
		switch strings.ToLower(strings.TrimSpace(f.KV().Architecture())) {
		case "qwen35", "qwen35moe", "qwen3next":
			interval = 4
		}
	}
	if interval > 1 && layers >= interval {
		for i := 0; i < layers; i++ {
			isRecr[i] = (i+1)%interval != 0
		}
		return isRecr
	}

	if f.KV().HeadCountMax() == 0 && (f.KV().Uint("ssm.inner_size") > 0 || f.KV().Uint("wkv.head_size") > 0 || f.KV().Uint("kda.head_dim") > 0) {
		for i := range isRecr {
			isRecr[i] = true
		}
	}
	return isRecr
}

// EffectiveNextNPredictLayers returns the number of built-in Multi-Token Prediction (MTP)
// draft layers in f, covering both standard nextn_predict_layers metadata and legacy
// Ollama qwen35/qwen35moe GGUFs that store inline "mtp.*" tensors.
func EffectiveNextNPredictLayers(f *gguf.Model) uint64 {
	if f == nil {
		return 0
	}
	if n := f.KV().Uint("nextn_predict_layers"); n > 0 {
		return n
	}
	if hasMTPDraft(f) {
		return 1
	}
	return 0
}

// ComputeKVBytesPerToken returns the GPU KV-cache bytes consumed per context token across all
// KV-bearing attention layers (plus any built-in f16 Multi-Token Prediction draft layers),
// honoring hybrid recurrent/attention architectures and the active KV cache quantization type.
func ComputeKVBytesPerToken(f *gguf.Model, kvCacheType string) uint64 {
	if f == nil {
		return 0
	}
	layers := f.KV().BlockCount()
	if layers == 0 {
		return 0
	}

	var headDim uint64
	if f.KV().HeadCountMax() > 0 {
		headDim = f.KV().EmbeddingLength() / f.KV().HeadCountMax()
	}
	keyLen := f.KV().Uint("attention.key_length")
	if keyLen == 0 {
		keyLen = headDim
	}
	valLen := f.KV().Uint("attention.value_length")
	if valLen == 0 {
		valLen = keyLen
	}
	if keyLen+valLen == 0 {
		return 0
	}

	isRecr := classifyModelRecurrentLayers(f)

	var totalLayerKVHeads uint64
	var maxLayerKVHeads uint64
	if kvArr := f.KV().KeyValue("attention.head_count_kv").Uints(); len(kvArr) > 0 {
		limit := min(len(kvArr), int(layers))
		for i := 0; i < limit; i++ {
			h := kvArr[i]
			if h > maxLayerKVHeads {
				maxLayerKVHeads = h
			}
			if i < len(isRecr) && isRecr[i] {
				continue
			}
			totalLayerKVHeads += h
		}
	} else {
		kvHeads := f.KV().HeadCountKVMin()
		if kvHeads == 0 {
			_, kvMax := f.KV().KeyValue("attention.head_count_kv").UintOK()
			if !kvMax {
				kvHeads = 1
			}
		}
		if kvHeads == 0 {
			kvHeads = 1
		}
		maxLayerKVHeads = kvHeads
		var attnLayers uint64
		for i := 0; i < int(layers); i++ {
			if i >= len(isRecr) || !isRecr[i] {
				attnLayers++
			}
		}
		totalLayerKVHeads = attnLayers * kvHeads
	}

	// Bytes per single KV scalar element (default f16/bf16 = 2.0 bytes/elem)
	bytesPerElem := 2.0
	switch strings.ToLower(strings.TrimSpace(kvCacheType)) {
	case "f32", "fp32":
		bytesPerElem = 4.0
	case "f16", "fp16", "bf16":
		bytesPerElem = 2.0
	case "f8_e4m3", "fp8", "q8_kv":
		bytesPerElem = 1.0
	case "q8_0":
		bytesPerElem = 34.0 / 32.0 // 1.0625 bytes/elem
	case "q5_1":
		bytesPerElem = 24.0 / 32.0 // 0.75 bytes/elem
	case "q5_0":
		bytesPerElem = 22.0 / 32.0 // 0.6875 bytes/elem
	case "q4_1":
		bytesPerElem = 20.0 / 32.0 // 0.625 bytes/elem
	case "q4_0", "iq4_nl":
		bytesPerElem = 18.0 / 32.0 // 0.5625 bytes/elem
	}

	targetBytesPerToken := float64(totalLayerKVHeads*(keyLen+valLen)) * bytesPerElem
	// Account for built-in Multi-Token Prediction (MTP) draft KV layers (allocated in f16 by ctx_dft) when present.
	if nextNLayers := EffectiveNextNPredictLayers(f); nextNLayers > 0 {
		dftKVHeads := maxLayerKVHeads
		if dftKVHeads == 0 {
			dftKVHeads = max(totalLayerKVHeads/max(layers, 1), 1)
		}
		targetBytesPerToken += float64(nextNLayers*dftKVHeads*(keyLen+valLen)) * 2.0
	}
	return uint64(math.Ceil(targetBytesPerToken))
}

// ComputeRecurrentBytesPerSlot estimates the FP32 recurrent/SSM/DeltaNet state buffer bytes
// allocated per parallel sequence slot (cparams.n_seq_max) across all recurrent layers.
// Returns 0 for pure-attention transformers.
func ComputeRecurrentBytesPerSlot(f *gguf.Model) uint64 {
	if f == nil {
		return 0
	}
	isRecr := classifyModelRecurrentLayers(f)
	var recurrentLayers uint64
	for _, r := range isRecr {
		if r {
			recurrentLayers++
		}
	}
	if recurrentLayers == 0 {
		return 0
	}

	var nEmbdR, nEmbdS uint64
	switch {
	case f.KV().Uint("wkv.head_size") > 0:
		wkvHead := f.KV().Uint("wkv.head_size")
		shift := max(f.KV().Uint("token_shift_count"), 1)
		embd := f.KV().EmbeddingLength()
		nEmbdR = shift * embd
		nEmbdS = embd * wkvHead
	case f.KV().Uint("kda.head_dim") > 0:
		kdaHead := f.KV().Uint("kda.head_dim")
		dConv := f.KV().Uint("ssm.conv_kernel")
		convHist := uint64(3)
		if dConv > 0 {
			convHist = dConv - 1
		}
		nHead := f.KV().HeadCountMax()
		nEmbdR = 3 * convHist * nHead * kdaHead
		nEmbdS = kdaHead * kdaHead * nHead
	case f.KV().Uint("ssm.inner_size") > 0:
		dInner := f.KV().Uint("ssm.inner_size")
		dState := f.KV().Uint("ssm.state_size")
		dConv := f.KV().Uint("ssm.conv_kernel")
		nGroup := f.KV().Uint("ssm.group_count")
		dtRank := f.KV().Uint("ssm.time_step_rank")
		var convCols uint64
		if dConv > 1 {
			convCols = dConv - 1
		}
		nEmbdR = convCols * (dInner + 2*nGroup*dState)
		nEmbdS = dState * dInner
		// When built-in MTP speculative decoding is active (default draft n_max=4 => n_pend=5),
		// llama_memory_recurrent allocates rs_replay pending conv columns plus spk/spv/spgb per slot.
		if EffectiveNextNPredictLayers(f) > 0 {
			const nPend = uint64(5)
			nEmbdR += nPend * (dInner + 2*nGroup*dState)
			nEmbdS += nPend*(nGroup*dState) + nPend*dInner + 2*nPend*dtRank
		}
	case f.KV().Uint("shortconv.l_cache") > 1:
		nEmbdR = f.KV().EmbeddingLength() * (f.KV().Uint("shortconv.l_cache") - 1)
	}
	if nEmbdR+nEmbdS == 0 {
		return 0
	}
	return recurrentLayers * (nEmbdR + nEmbdS) * 4
}

// ComputePagedKVTokensFromBudget converts a GPU KV byte budget into a 16-token aligned
// unified KV pool size based on the model's attention layers, KV heads, head dim, and KV quantization type.
// Accurately handles both standard transformers and hybrid architectures (e.g. Qwen3.5/Qwen3.8 Gated DeltaNet
// with per-layer attention.head_count_kv arrays or full_attention_interval, and explicit key/value head lengths).
func ComputePagedKVTokensFromBudget(f *gguf.Model, kvCacheType string, budgetBytes uint64, minCtx int) int {
	if f == nil || budgetBytes == 0 {
		return 0
	}
	bytesPerToken := ComputeKVBytesPerToken(f, kvCacheType)
	if bytesPerToken == 0 {
		return 0
	}

	tokens := int(budgetBytes / bytesPerToken)
	if minCtx > 0 && tokens < minCtx {
		tokens = minCtx
	}
	if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 && tokens > trainCtx {
		tokens = trainCtx
	}
	return AlignPagedKVTokens(tokens)
}

func newLlamaServerHTTPClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			DisableKeepAlives: true,
			Proxy:             nil,
		},
	}
}

var defaultLlamaServerHTTPClient = newLlamaServerHTTPClient()

func (s *llamaServerRunner) httpClient() *http.Client {
	if s.client != nil {
		return s.client
	}
	return defaultLlamaServerHTTPClient
}

func (s *llamaServerRunner) ModelPath() string {
	return s.modelPath
}

func (s *llamaServerRunner) Pid() int {
	if s.cmd != nil && s.cmd.Process != nil {
		return s.cmd.Process.Pid
	}
	return 0
}

func (s *llamaServerRunner) GetPort() int {
	return s.port
}

func (s *llamaServerRunner) HasExited() bool {
	if s.done != nil {
		select {
		case <-s.done:
			return true
		default:
			return false
		}
	}
	return s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0
}

func (s *llamaServerRunner) llamaServerMediaMarker() string {
	if s.mediaMarker != "" {
		return s.mediaMarker
	}
	return "<__media__>"
}

func newLlamaServerMediaMarker() string {
	var b [16]byte
	if _, err := crand.Read(b[:]); err == nil {
		return fmt.Sprintf("<__ollama_media_%x__>", b)
	}

	return fmt.Sprintf("<__ollama_media_%d_%d__>", time.Now().UnixNano(), rand.Int63())
}

func (s *llamaServerRunner) completionPrompt(prompt, leadingBOS string) string {
	if s.tokenizerAddsBOS() {
		if leadingBOS != "" && strings.HasPrefix(prompt, leadingBOS) {
			return strings.TrimPrefix(prompt, leadingBOS)
		}

		if strings.HasPrefix(prompt, "<bos>") {
			return strings.TrimPrefix(prompt, "<bos>")
		}
	}

	return prompt
}

func (s *llamaServerRunner) tokenizerAddsBOS() bool {
	if s.metadata == nil {
		return false
	}

	kv := s.metadata.KV()

	// llama.cpp forces add_bos on for Gemma4 at load time, even for GGUFs
	// whose tokenizer.ggml.add_bos_token metadata is explicitly false. Some
	// GGUFs omit tokenizer.ggml.pre and are still treated as Gemma4 from
	// tokenizer.ggml.model.
	if kv.String("tokenizer.ggml.pre") == "gemma4" || kv.String("tokenizer.ggml.model") == "gemma4" {
		return true
	}

	// Elsewhere an explicit add_bos_token wins; the lfm2 pre-tokenizer only
	// changes llama.cpp's default when the GGUF does not set it.
	if kv.Has("tokenizer.ggml.add_bos_token") {
		return kv.Bool("tokenizer.ggml.add_bos_token")
	}
	return kv.String("tokenizer.ggml.pre") == "lfm2"
}

func (s *llamaServerRunner) effectiveRequestNumCtx(reqNumCtx int) int {
	runnerCtx := s.ContextLength()
	if runnerCtx <= 0 {
		runnerCtx = s.options.NumCtx
	}
	if reqNumCtx > 0 && (runnerCtx <= 0 || reqNumCtx < runnerCtx) {
		return reqNumCtx
	}
	return runnerCtx
}

func (s *llamaServerRunner) completionPromptForRequest(ctx context.Context, req CompletionRequest) (any, error) {
	var reqNumCtx int
	if req.Options != nil {
		reqNumCtx = req.Options.NumCtx
	}
	effCtx := s.effectiveRequestNumCtx(reqNumCtx)
	prompt := s.completionPrompt(req.Prompt, req.LeadingBOS)
	noShift := s.requestDisablesShift(req.Shift, reqNumCtx, effCtx)
	if !noShift && (!req.Truncate || len(req.Media) > 0 || effCtx <= 1 || len(prompt) < effCtx) {
		return prompt, nil
	}

	tokens, err := s.tokenize(ctx, prompt, true)
	if err != nil {
		return nil, err
	}

	if noShift {
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, effCtx, len(tokens))
		return tokens, err
	}

	fullPromptLimit := effCtx - 1
	if len(tokens) <= fullPromptLimit {
		return prompt, nil
	}

	if !s.launch.config.ContextShift || !req.Shift {
		return nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
	}

	nKeep := req.Options.NumKeep
	if nKeep < 0 {
		nKeep = len(tokens)
	}
	if s.tokenizerAddsBOS() {
		nKeep++
	}
	nKeep = min(nKeep, fullPromptLimit)

	limit := contextShiftPromptLimit(effCtx, nKeep)
	discard := len(tokens) - limit
	truncated := make([]int, 0, limit)
	truncated = append(truncated, tokens[:nKeep]...)
	truncated = append(truncated, tokens[nKeep+discard:]...)

	slog.Warn("truncating input prompt", "limit", limit, "prompt", len(tokens), "keep", nKeep, "new", len(truncated))
	return truncated, nil
}

// requestDisablesShift reports whether a shift:false request must be enforced
// here because the runner was launched with context shift (or with a larger
// shared context capacity than this request's per-call num_ctx).
func (s *llamaServerRunner) requestDisablesShift(shift bool, reqNumCtx, effCtx int) bool {
	if shift || effCtx <= 1 || len(s.launch.projectors) > 0 {
		return false
	}
	return s.launch.config.ContextShift || (reqNumCtx > 0 && effCtx < s.ContextLength())
}

// noShiftNumPredict caps numPredict so generation stops when the context is
// full, before llama-server would shift.
func noShiftNumPredict(numPredict, numCtx, promptTokens int) (int, error) {
	remaining := numCtx - promptTokens
	if remaining <= 0 {
		return 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
	}
	if numPredict < 0 || numPredict > remaining {
		return remaining, nil
	}
	return numPredict, nil
}

func contextShiftPromptLimit(numCtx, numKeep int) int {
	if numCtx <= 1 {
		return 0
	}

	numKeep = max(0, min(numKeep, numCtx-1))

	// Match the old runners' first context shift: preserve num_keep, then free
	// roughly half of the remaining context before generation needs the slot.
	return numCtx - max((numCtx-numKeep)/2, 1)
}

func (s *llamaServerRunner) ContextLength() int {
	s.memoryMu.RLock()
	fitted := s.fittedNumCtx
	s.memoryMu.RUnlock()
	if fitted > 0 && (s.options.NumCtx <= 0 || fitted < s.options.NumCtx) {
		return fitted
	}
	return s.options.NumCtx
}

func (s *llamaServerRunner) FittedKVPoolTokens() int {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()
	return s.fittedNumCtx
}

func (s *llamaServerRunner) FittedParallel() int {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()
	return s.fittedNumParallel
}

// FetchKVPagedStats queries live block-paged KV + RadixTree telemetry from llama-server's /props endpoint.
func (s *llamaServerRunner) FetchKVPagedStats(ctx context.Context) (KVPagedStats, bool) {
	if s.port <= 0 || s.HasExited() {
		return KVPagedStats{}, false
	}
	reqCtx, cancel := context.WithTimeout(ctx, 250*time.Millisecond)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/props", s.port), nil)
	if err != nil {
		return KVPagedStats{}, false
	}
	resp, err := s.httpClient().Do(req)
	if err != nil {
		return KVPagedStats{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return KVPagedStats{}, false
	}

	var payload struct {
		KVCache *KVPagedStats `json:"kv_cache"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil || payload.KVCache == nil || !payload.KVCache.Paged {
		return KVPagedStats{}, false
	}
	return *payload.KVCache, true
}

func (s *llamaServerRunner) FetchVRAMStatus(ctx context.Context) (VRAMStatus, bool) {
	if s.port <= 0 || s.HasExited() {
		return VRAMStatus{}, false
	}
	reqCtx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/internal/vram/status", s.port), nil)
	if err != nil {
		return VRAMStatus{}, false
	}
	resp, err := s.httpClient().Do(req)
	if err != nil {
		return VRAMStatus{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return VRAMStatus{}, false
	}
	var st VRAMStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return VRAMStatus{}, false
	}
	s.recordVMMUnmappedDelta(st)
	return st, true
}

func computeVMMUnmappedDelta(st VRAMStatus) uint64 {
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
	return unmapped
}

func (s *llamaServerRunner) recordVMMUnmappedDelta(st VRAMStatus) {
	delta := computeVMMUnmappedDelta(st)
	s.memoryMu.Lock()
	s.vmmUnmappedDelta = delta
	s.memoryMu.Unlock()
}

// syncAuthoritativeVRAMStatus populates runner memory, device breakdown, layer counts,
// fitted context length, and parallel slots directly from llama-server's structured JSON
// endpoint, replacing fragile stderr log-regex scraping as the primary post-load source.
func (s *llamaServerRunner) syncAuthoritativeVRAMStatus(ctx context.Context) {
	st, ok := s.FetchVRAMStatus(ctx)
	if !ok {
		return
	}
	s.memoryMu.Lock()
	defer s.memoryMu.Unlock()

	if st.NCtx > 0 {
		s.fittedNumCtx = st.NCtx
	}
	if st.NSlots > 0 {
		s.fittedNumParallel = st.NSlots
	}
	if st.TotalLayers > 0 {
		s.totalLayers = uint64(st.TotalLayers)
		s.gpuLayers = uint64(max(st.GPULayers, 0))
	}
	if len(st.Devices) > 0 || st.HostBytes > 0 {
		if s.vramByDevice == nil {
			s.vramByDevice = make(map[string]uint64, len(st.Devices))
		} else {
			clear(s.vramByDevice)
		}
		var gpuSum, gpuModelSum uint64
		for devName, bd := range st.Devices {
			gpuSum += bd.TotalBytes
			gpuModelSum += bd.ModelBytes
			if members, isMeta := parseMetaBackendDevices(devName); isMeta {
				var gpuMembers []string
				for _, m := range members {
					if isGPUBuffer(m) {
						gpuMembers = append(gpuMembers, deviceName(m))
					}
				}
				if len(gpuMembers) > 0 {
					share := bd.TotalBytes / uint64(len(gpuMembers))
					rem := bd.TotalBytes % uint64(len(gpuMembers))
					for i, dev := range gpuMembers {
						add := share
						if i == 0 {
							add += rem
						}
						s.vramByDevice[dev] += add
					}
					continue
				}
			}
			s.vramByDevice[deviceName(devName)] += bd.TotalBytes
		}
		s.memGPU = gpuSum
		s.memTotal = gpuSum + st.HostBytes
		s.memCPUMappedModel = st.HostMappedModelBytes
		s.memModelFileBacked = gpuModelSum + st.HostMappedModelBytes
		s.authoritativeVRAMSynced = true
	}
}

func (s *llamaServerRunner) postInternalVRAM(ctx context.Context, path string, reqBody any, respOut any, timeout time.Duration) error {
	if s.port <= 0 || s.HasExited() {
		return errors.New("llama-server is not running")
	}
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	bodyBytes, err := json.Marshal(reqBody)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d%s", s.port, path), bytes.NewReader(bodyBytes))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.httpClient().Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("internal vram %s failed (%d): %s", path, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return json.NewDecoder(resp.Body).Decode(respOut)
}

func (s *llamaServerRunner) TrimVRAM(ctx context.Context, trimReq VRAMTrimRequest) (VRAMTrimResponse, error) {
	var out VRAMTrimResponse
	err := s.postInternalVRAM(ctx, "/internal/vram/trim", trimReq, &out, 5*time.Second)
	if err == nil {
		s.recordVMMUnmappedDelta(out.Status)
	}
	return out, err
}

func (s *llamaServerRunner) ParkWeights(ctx context.Context, targetBytes uint64) (VRAMParkResponse, error) {
	var out VRAMParkResponse
	err := s.postInternalVRAM(ctx, "/internal/vram/park", map[string]uint64{"bytes": targetBytes}, &out, 10*time.Second)
	if err == nil {
		s.recordVMMUnmappedDelta(out.Status)
	}
	return out, err
}

func (s *llamaServerRunner) UnparkWeights(ctx context.Context) (VRAMUnparkResponse, error) {
	var out VRAMUnparkResponse
	err := s.postInternalVRAM(ctx, "/internal/vram/unpark", map[string]any{}, &out, 2*time.Minute)
	if err == nil {
		s.recordVMMUnmappedDelta(out.Status)
	}
	return out, err
}

// FindLlamaServer locates the llama-server binary in lib/ollama/.
// There is a single binary that dynamically loads GPU backends at runtime.
func FindLlamaServer() (string, error) {
	path, candidates, err := findLlamaCppBinary("llama-server", defaultLlamaCppBinarySearch())
	if err != nil {
		return "", fmt.Errorf("llama-server binary not found (checked: %s). Run 'cmake -S llama/server --preset cpu && cmake --build --preset cpu' first", strings.Join(candidates, ", "))
	}
	return path, nil
}

func buildLlamaServerCLIParams(launch llamaServerLaunchConfig, port int) []string {
	kvTokens := launch.kvPoolTokens
	if kvTokens <= 0 {
		kvTokens = launch.opts.NumCtx * max(launch.numParallel, 1)
	}
	if !launch.embedding {
		kvTokens = AlignPagedKVTokens(kvTokens)
	}

	// Build CLI flags — minimal set, let llama-server auto-detect the rest
	params := []string{
		"--model", launch.modelPath,
		"--port", strconv.Itoa(port),
		"--host", "127.0.0.1",
		"--no-webui",
		"--offline",
		"-c", strconv.Itoa(kvTokens),
	}
	// The questions of a decision request share their prompt only while they
	// run in parallel slots. For completion models, enable --kv-unified so all
	// concurrent slots share the 16-token block-paged KV pool and global LRU RadixTree
	// zero-copy without static contiguous per-slot KV partitioning.
	if launch.decision {
		params = append(params, "-np", "16", "--kv-unified", "--cache-ram", "0")
	} else if launch.embedding {
		params = append(params, "-np", strconv.Itoa(max(launch.numParallel, 1)))
	} else {
		params = append(params, "-np", strconv.Itoa(max(launch.numParallel, 1)), "--kv-unified", "--cache-ram", "0")
	}
	params = appendLlamaServerLogArgs(params)
	params = appendJinjaArgs(params, launch.config)

	params = appendMMProjArgs(params, launch)
	params = appendDraftArgs(params, launch.draftType, launch.config.DraftModelPath, launch.opts)

	params = append(params, imageTokenServerArgs(launch.modelArch)...)

	for _, adapter := range launch.adapters {
		slog.Warn("LoRA adapters are deprecated and will be removed in a future release", "adapter", adapter)
		params = append(params, "--lora", adapter)
	}

	params = appendLoadModeArgs(params, launch.opts, launch.gpus)

	// KV cache type
	if launch.kvCacheType != "" {
		params = append(params, "--cache-type-k", launch.kvCacheType, "--cache-type-v", launch.kvCacheType)
	}

	params = appendFlashAttentionArgs(params, launch.gpus)

	params = appendBatchArgs(params, launch.opts, launch.embedding, launch.numParallel)

	params = appendGPUOffloadArgs(params, launch)

	// Thread count — only pass if user explicitly set it.
	// Default behavior: let llama-server auto-detect.
	if launch.opts.NumThread > 0 {
		params = append(params, "-t", strconv.Itoa(launch.opts.NumThread))
	}

	params = appendSplitModeArgs(params, launch)

	params = appendContextShiftArgs(params, launch.opts, launch.config.ContextShift)
	return params
}

// startLlamaServer spawns the upstream llama-server process with appropriate CLI flags.
func startLlamaServer(launch llamaServerLaunchConfig, out io.Writer) (cmd *exec.Cmd, port int, err error) {
	exe, err := FindLlamaServer()
	if err != nil {
		return nil, 0, err
	}

	// Allocate a port
	port = 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		var l *net.TCPListener
		if l, err = net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		slog.Debug("ResolveTCPAddr failed, using random port")
		port = rand.Intn(65535-49152) + 49152
	}

	params := buildLlamaServerCLIParams(launch, port)

	// Set up library paths for GPU backend discovery
	cmd = exec.Command(exe, params...)

	if out != nil {
		// os/exec serializes Write calls when stdout and stderr share a writer.
		cmd.Stdout = out
		cmd.Stderr = out
	}
	cmd.SysProcAttr = LlamaServerSysProcAttr
	SetupLlamaServerCommandEnv(cmd, exe, launch.gpuLibs, launch.extraEnvsForStart())

	slog.Info("starting llama-server", "cmd", cmd)
	slog.Debug("subprocess", "", filteredEnv(cmd.Env))

	if err = cmd.Start(); err != nil {
		return nil, 0, err
	}

	if err = AddRunnerToJob(cmd.Process.Pid); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, 0, fmt.Errorf("assign llama-server to runner job: %w", err)
	}
	return cmd, port, nil
}

// SetupLlamaServerCommandEnv configures the environment for a llama-server
// subprocess so discovery and real model runners use the same library search
// paths and GPU backend selection.
func SetupLlamaServerCommandEnv(cmd *exec.Cmd, exe string, gpuLibs []string, extraEnvs map[string]string) {
	cmd.Env = os.Environ()

	envUpdates := make(map[string]string, len(extraEnvs)+2)
	for k, v := range extraEnvs {
		envUpdates[k] = v
	}

	libraryPaths := llamaServerLibraryPaths(exe, gpuLibs, envUpdates)
	pathEnv := llamaServerLibraryPathEnv()
	envUpdates[pathEnv] = strings.Join(libraryPaths, string(filepath.ListSeparator))

	applied := make(map[string]bool, len(envUpdates))
	for i := range cmd.Env {
		key, _, ok := strings.Cut(cmd.Env[i], "=")
		if !ok {
			continue
		}
		for updateKey, updateVal := range envUpdates {
			if strings.EqualFold(key, updateKey) {
				cmd.Env[i] = updateKey + "=" + updateVal
				applied[updateKey] = true
			}
		}
	}
	for key, val := range envUpdates {
		if !applied[key] {
			cmd.Env = append(cmd.Env, key+"="+val)
		}
	}
}

func llamaServerLibraryPathEnv() string {
	switch runtime.GOOS {
	case "windows":
		return "PATH"
	case "darwin":
		return "DYLD_LIBRARY_PATH"
	default:
		return "LD_LIBRARY_PATH"
	}
}

func llamaServerLibraryPaths(exe string, gpuLibs []string, envUpdates map[string]string) []string {
	llamaDir := filepath.Dir(exe)
	seen := map[string]bool{}
	var libraryPaths []string
	addPath := func(path string) {
		if path == "" || seen[path] {
			return
		}
		seen[path] = true
		libraryPaths = append(libraryPaths, path)
	}

	// Library path ordering:
	// 1. llama-server's own directory — ggml-base, ggml-cpu, libllama
	// 2. GPU variant directories — cublas, cudart, backend DLL/.so
	// 3. User/system library path
	addPath(llamaDir)
	for _, dir := range gpuLibs {
		if dir == ml.LibOllamaPath || dir == llamaDir {
			continue
		}
		if envUpdates["GGML_BACKEND_PATH"] == "" {
			if backend := findLlamaServerGPUBackend(dir); backend != "" {
				envUpdates["GGML_BACKEND_PATH"] = backend
			}
		}
		addPath(dir)
	}
	if libraryPath, ok := os.LookupEnv(llamaServerLibraryPathEnv()); ok {
		for _, dir := range filepath.SplitList(libraryPath) {
			addPath(dir)
		}
	}
	return adjustPlatformLibraryPaths(libraryPaths, gpuLibs)
}

func findLlamaServerGPUBackend(dir string) string {
	patterns := []string{
		"libggml-*.so*",
		"libggml-*.dylib",
		"libggml-*.dll",
		"ggml-*.dll",
	}
	var candidates []string
	for _, pattern := range patterns {
		matches, _ := filepath.Glob(filepath.Join(dir, pattern))
		candidates = append(candidates, matches...)
	}
	slices.Sort(candidates)

	for _, match := range candidates {
		if isLlamaServerGPUBackend(match) {
			return match
		}
	}
	return ""
}

func isLlamaServerGPUBackend(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	for _, prefix := range []string{
		"libggml-base",
		"ggml-base",
		"libggml-cpu",
		"ggml-cpu",
	} {
		if strings.HasPrefix(name, prefix) {
			return false
		}
	}
	return true
}

func embeddingBatchSize(opts api.Options, numParallel int) int {
	batchSize := opts.NumBatch
	if batchSize <= 0 {
		return 0
	}
	if opts.NumCtx > 0 {
		batchSize = min(batchSize, opts.NumCtx*max(numParallel, 1))
	}
	return batchSize
}

func appendLlamaServerLogArgs(params []string) []string {
	// Default to LOG_LEVEL_INFO (3) to keep startup/offload/timing lines without flooding
	// journald with GGUF KV arrays and per-slot trace lines; enable TRACE (4) under OLLAMA_DEBUG.
	verbosity := "3"
	if envconfig.LogLevel() <= slog.LevelDebug {
		verbosity = "4"
	}
	return append(params,
		"--log-verbosity", verbosity,
		"--no-log-prefix",
		"--no-log-timestamps",
	)
}

func appendBatchArgs(params []string, opts api.Options, embedding bool, numParallel int) []string {
	if embedding {
		params = append(params, "--embedding")
		if batchSize := embeddingBatchSize(opts, numParallel); batchSize > 0 {
			params = append(params, "-b", strconv.Itoa(batchSize), "-ub", strconv.Itoa(batchSize))
		}
		return params
	}

	if opts.NumBatch > 0 {
		params = append(params, "-b", strconv.Itoa(opts.NumBatch), "-ub", strconv.Itoa(opts.NumBatch))
	}
	return params
}

// LlamaServerFlashAttention resolves the flash-attention mode passed to llama-server.
func LlamaServerFlashAttention(gpus []ml.DeviceInfo) ml.FlashAttentionType {
	enabled := envconfig.FlashAttention(false)
	userSet := enabled == envconfig.FlashAttention(true)
	if userSet {
		if enabled {
			return ml.FlashAttentionEnabled
		}
		return ml.FlashAttentionDisabled
	}

	if !ml.FlashAttentionSupported(gpus) {
		return ml.FlashAttentionDisabled
	}
	return ml.FlashAttentionAuto
}

func appendFlashAttentionArgs(params []string, gpus []ml.DeviceInfo) []string {
	switch LlamaServerFlashAttention(gpus) {
	case ml.FlashAttentionEnabled:
		return append(params, "--flash-attn", "on")
	case ml.FlashAttentionDisabled:
		return append(params, "--flash-attn", "off")
	default:
		return append(params, "--flash-attn", "auto")
	}
}

// appendLoadModeArgs selects llama-server's single model loading mode. Integrated
// GPUs share memory with the CPU: Linux CUDA/ROCm use direct I/O to skip the page
// cache, Windows CUDA/ROCm skip the pinned host buffer, and Vulkan uses mmap
// because non-mmap loads place CPU-resident tensors in a host buffer drawn from
// the same device budget as the weights.
func appendLoadModeArgs(params []string, opts api.Options, gpus []ml.DeviceInfo) []string {
	for _, g := range gpus {
		if !g.Integrated {
			continue
		}
		if strings.EqualFold(g.Library, "Vulkan") {
			return append(params, "--load-mode", "mmap")
		}
		if strings.EqualFold(g.Library, "CUDA") || strings.EqualFold(g.Library, "ROCm") {
			if runtime.GOOS == "linux" {
				return append(params, "--load-mode", "dio")
			}
			// On Windows an iGPU's device buffers and pinned host buffers
			// (cudaMallocHost/hipHostMalloc) both come out of the same WDDM
			// shared-memory budget (about half of system RAM). llama-server
			// disables mmap for iGPUs and places CPU-side weights in pinned
			// host memory, which --fit does not count, so a partially
			// offloaded model overflows the budget and the KV cache or
			// compute buffer allocation fails ("unable to allocate ROCm0
			// buffer"). Keep CPU-side weights in ordinary pageable memory.
			if runtime.GOOS == "windows" {
				params = append(params, "--no-host")
			}
			break
		}
	}

	if opts.UseMMap != nil && !*opts.UseMMap {
		return append(params, "--load-mode", "none")
	}

	return params
}

func appendGPUOnlyFitArgs(params []string, launch llamaServerLaunchConfig) []string {
	params = append(params, "--fit", "gpu-only")
	_, hasExtraEnv := launch.extraEnvs[llamaArgFitTargetEnv]
	envVal, hasOSEnv := os.LookupEnv(llamaArgFitTargetEnv)
	if !hasExtraEnv && (!hasOSEnv || strings.TrimSpace(envVal) == "") {
		params = append(params, "--fit-target", strconv.Itoa(DefaultGPUOnlyFitTargetMiB))
	}
	if launch.config.FitMinCtx > 0 {
		params = append(params, "--fit-ctx", strconv.Itoa(launch.config.FitMinCtx))
	}
	if launch.config.FitMinSlots > 0 {
		params = append(params, "--fit-min-slots", strconv.Itoa(launch.config.FitMinSlots))
	}
	return params
}

func appendGPUOffloadArgs(params []string, launch llamaServerLaunchConfig) []string {
	if launch.opts.NumGPU > 0 {
		params = append(params, "-ngl", strconv.Itoa(launch.opts.NumGPU))
		if launch.config.GPUOnly {
			params = appendGPUOnlyFitArgs(params, launch)
		}
		return params
	}
	if launch.opts.NumGPU == 0 {
		return append(params, "-ngl", "0")
	}
	if launch.config.GPUOnly {
		params = append(params, "-ngl", "all")
		return appendGPUOnlyFitArgs(params, launch)
	}
	return params
}

func appendMainGPUArgs(params []string, opts api.Options) []string {
	if opts.MainGPU == nil {
		return params
	}

	return append(params, "--split-mode", "none", "--main-gpu", strconv.Itoa(*opts.MainGPU))
}

var unsupportedTensorParallelArches = map[string]bool{
	"apertus":        true,
	"clover_moe":     true,
	"zaya1":          true,
	"grok":           true,
	"mpt":            true,
	"bloom":          true,
	"jais":           true,
	"refact":         true,
	"plamo2":         true,
	"minicpm3":       true,
	"gemma3n":        true,
	"mamba":          true,
	"mamba2":         true,
	"jamba":          true,
	"falcon_h1":      true,
	"inkling2":       true,
	"inkling2_loop":  true,
	"olmo2":          true,
	"olmoe":          true,
	"deepseek2":      true,
	"deepseek32":     true,
	"hy_v4":          true,
	"hy_v4_flash":    true,
	"dots3note":      true,
	"xing4_0":        true,
	"glm_dsa":        true,
	"bitnet":         true,
	"t5":             true,
	"cohere_asr_v2":  true,
	"nemotron_h":     true,
	"nemotron_h_moe": true,
	"granite_hybrid": true,
	"minimax_01":     true,
	"minimax_m2":     true,
	"minimax_m3":     true,
	"mistral4":       true,
	"mistral_large4": true,
	"mellum":         true,
	"flint":          true,
	"laguna":         true,
	"kimi_linear":    true,
	"bailingmoe3":    true,
	"kimi_k3":        true,
	"kimi_k31":       true,
	"raon1_mini":     true,
	"qwen3tts":       true,
	"limite":         true,
}

// SupportsTensorParallelArch reports whether llama.cpp's meta-backend Tensor Parallelism
// (--split-mode tensor) supports the given GGUF architecture.
func SupportsTensorParallelArch(arch string, hasHadamard bool) bool {
	if hasHadamard {
		return false
	}
	a := strings.ToLower(strings.TrimSpace(arch))
	if a == "" || a == "unknown" {
		return true
	}
	return !unsupportedTensorParallelArches[a]
}

func virtualCUDADevicesCount() int {
	raw := strings.TrimSpace(os.Getenv("GGML_CUDA_DEVICES"))
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 2 {
		return 0
	}
	return n
}

func nonCPUGPUs(gpus []ml.DeviceInfo) []ml.DeviceInfo {
	var out []ml.DeviceInfo
	for _, g := range gpus {
		if !strings.EqualFold(g.Library, "cpu") {
			out = append(out, g)
		}
	}
	return out
}

// AreGPUsTensorParallelCapable checks whether a multi-GPU set supports native Tensor Parallelism.
// When requireP2P is true ("auto" mode), also requires discrete homogeneous GPUs without explicit P2P disablement
// and reasonably balanced VRAM capacities (maxTotal <= 2 * minTotal).
func AreGPUsTensorParallelCapable(gpus []ml.DeviceInfo, requireP2P bool) bool {
	devs := nonCPUGPUs(gpus)
	if len(devs) == 0 {
		return false
	}
	if len(devs) == 1 {
		if virtualCUDADevicesCount() < 2 {
			return false
		}
		lib := strings.ToLower(devs[0].Library)
		return lib == "rocm" || lib == "cuda"
	}

	baseLib := strings.ToLower(strings.TrimSpace(devs[0].Library))
	if baseLib != "rocm" && baseLib != "cuda" && baseLib != "vulkan" {
		return false
	}

	var minTotal, maxTotal uint64
	for _, g := range devs {
		if !strings.EqualFold(g.Library, baseLib) {
			return false
		}
		if requireP2P {
			if g.Integrated {
				return false
			}
			if g.P2PCapable != nil && !*g.P2PCapable {
				return false
			}
			if g.TotalMemory > 0 {
				if minTotal == 0 || g.TotalMemory < minTotal {
					minTotal = g.TotalMemory
				}
				if g.TotalMemory > maxTotal {
					maxTotal = g.TotalMemory
				}
			}
		}
	}
	if requireP2P && minTotal > 0 && maxTotal > minTotal*2 {
		return false
	}
	return true
}

func supportsAutoQ8KVCache(f *gguf.Model) bool {
	if f == nil {
		return false
	}
	arch := strings.ToLower(strings.TrimSpace(f.KV().Architecture()))
	if arch == "grok" {
		return false
	}
	embd := f.KV().EmbeddingLength()
	maxHead := f.KV().HeadCountMax()
	var baseHeadDim uint64
	if maxHead > 0 {
		baseHeadDim = embd / maxHead
	}
	scalarKeyLen := f.KV().Uint("attention.key_length")
	scalarValLen := f.KV().Uint("attention.value_length")
	hcArr := f.KV().KeyValue("attention.head_count").Uints()
	kArr := f.KV().KeyValue("attention.key_length").Uints()
	vArr := f.KV().KeyValue("attention.value_length").Uints()
	isRecr := classifyModelRecurrentLayers(f)

	isSupportedSymHeadDim := func(dk, dv uint64) bool {
		if dk == 0 || dk != dv {
			return false
		}
		switch dk {
		case 64, 96, 128, 256:
			return true
		default:
			return false
		}
	}

	layers := int(f.KV().BlockCount())
	if layers <= 0 {
		dk := scalarKeyLen
		if dk == 0 {
			dk = baseHeadDim
		}
		dv := scalarValLen
		if dv == 0 {
			dv = dk
		}
		return isSupportedSymHeadDim(dk, dv)
	}

	checkedKVLayer := false
	for i := range layers {
		if i < len(isRecr) && isRecr[i] {
			continue
		}
		layerHeadDim := baseHeadDim
		if i < len(hcArr) {
			if hcArr[i] == 0 {
				continue
			}
			layerHeadDim = embd / hcArr[i]
		}
		dk := scalarKeyLen
		if i < len(kArr) && kArr[i] > 0 {
			dk = kArr[i]
		}
		if dk == 0 {
			dk = layerHeadDim
		}
		dv := scalarValLen
		if i < len(vArr) && vArr[i] > 0 {
			dv = vArr[i]
		}
		if dv == 0 {
			dv = dk
		}
		if !isSupportedSymHeadDim(dk, dv) {
			return false
		}
		checkedKVLayer = true
	}
	if swaK := f.KV().Uint("attention.key_length_swa"); swaK > 0 {
		swaV := f.KV().Uint("attention.value_length_swa")
		if swaV == 0 {
			swaV = swaK
		}
		if !isSupportedSymHeadDim(swaK, swaV) {
			return false
		}
	}
	return checkedKVLayer
}

// EffectiveKVCacheType resolves the KV cache quantization type:
//   - Explicit OLLAMA_KV_CACHE_TYPE override if configured.
//   - "f16" when FlashAttention is disabled, metadata is absent, or head dimensions/architecture
//     are incompatible with GPU quantized FlashAttention.
//   - Automatic GGUF weight-precision match: "f16" when 2D+ block weight matrices are
//     predominantly floating-point (F32/F16/BF16/F64), and "q8_0" when predominantly <=8-bit quantized.
func EffectiveKVCacheType(f *gguf.Model, flashAttn ml.FlashAttentionType) string {
	if raw := strings.ToLower(strings.TrimSpace(envconfig.KvCacheType())); raw != "" {
		return raw
	}
	if flashAttn == ml.FlashAttentionDisabled || f == nil || !supportsAutoQ8KVCache(f) {
		return "f16"
	}
	isFloatTensor := func(tt gguf.TensorType) bool {
		switch tt {
		case gguf.TensorTypeF32, gguf.TensorTypeF16, gguf.TensorTypeBF16, gguf.TensorTypeF64:
			return true
		default:
			return false
		}
	}
	var blkFloatBytes, blkQuantBytes int64
	var anyFloatBytes, anyQuantBytes int64
	for _, ti := range f.Tensors().Items() {
		if ti.Name == "" || len(ti.Shape) < 2 {
			continue
		}
		nb := ti.NumBytes()
		if nb <= 0 {
			continue
		}
		isFloat := isFloatTensor(ti.Type)
		if isFloat {
			anyFloatBytes += nb
		} else {
			anyQuantBytes += nb
		}
		if strings.HasPrefix(ti.Name, "blk.") {
			if isFloat {
				blkFloatBytes += nb
			} else {
				blkQuantBytes += nb
			}
		}
	}
	floatTotal, quantTotal := blkFloatBytes, blkQuantBytes
	if floatTotal == 0 && quantTotal == 0 {
		floatTotal, quantTotal = anyFloatBytes, anyQuantBytes
	}
	if quantTotal > floatTotal {
		return "q8_0"
	}
	return "f16"
}

// ParseTensorSplitWeights parses a comma-separated positive weight list (e.g. "2,1").
func ParseTensorSplitWeights(raw string) ([]float64, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	parts := strings.Split(trimmed, ",")
	weights := make([]float64, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			return nil, fmt.Errorf("invalid tensor_split %q: empty weight entry", raw)
		}
		w, err := strconv.ParseFloat(p, 64)
		if err != nil || math.IsNaN(w) || math.IsInf(w, 0) || w <= 0 {
			return nil, fmt.Errorf("invalid tensor_split weight %q: must be a positive number", p)
		}
		weights = append(weights, w)
	}
	return weights, nil
}

func FormatTensorSplitWeights(weights []float64) string {
	if len(weights) == 0 {
		return ""
	}
	parts := make([]string, len(weights))
	for i, w := range weights {
		parts[i] = strconv.FormatFloat(w, 'f', -1, 64)
	}
	return strings.Join(parts, ",")
}

func modelHeadCountsCleanlyDivideWeights(f *gguf.Model, weights []float64, nDevs int) bool {
	if nDevs <= 1 {
		return true
	}
	if len(weights) == 0 {
		if f == nil {
			return true
		}
		nHead := f.KV().HeadCountMax()
		nHeadKV := f.KV().HeadCountKVMin()
		if nHeadKV > 0 && int(nHeadKV)%nDevs != 0 {
			return false
		}
		if nHead > 0 && int(nHead)%nDevs != 0 {
			return false
		}
		return true
	}
	if len(weights) != nDevs {
		return false
	}
	var sum float64
	for _, w := range weights {
		if w <= 0 {
			return false
		}
		sum += w
	}
	if sum <= 0 || f == nil {
		return sum > 0
	}
	checkHeads := func(heads uint64) bool {
		if heads == 0 {
			return true
		}
		allocated := 0
		for _, w := range weights {
			exact := (float64(heads) * w) / sum
			rounded := math.Round(exact)
			if rounded < 1 || math.Abs(exact-rounded) > 1e-4 {
				return false
			}
			allocated += int(rounded)
		}
		return allocated == int(heads)
	}
	return checkHeads(f.KV().HeadCountKVMin()) && checkHeads(f.KV().HeadCountMax())
}

// ResolveMultiGPUSplitMode selects "cpu", "single", "tp" (--split-mode tensor), or "layer" (--split-mode layer).
func ResolveMultiGPUSplitMode(configuredMode, modelArch string, hasHadamard bool, gpus []ml.DeviceInfo, embedding, fullOffload bool) string {
	return ResolveMultiGPUSplitModeWithWeights(configuredMode, modelArch, hasHadamard, nil, gpus, nil, embedding, fullOffload)
}

// ResolveMultiGPUSplitModeWithWeights selects "cpu", "single", "tp", or "layer" accounting for
// optional asymmetric --tensor-split weights and attention KV-head divisibility.
func ResolveMultiGPUSplitModeWithWeights(configuredMode, modelArch string, hasHadamard bool, f *gguf.Model, gpus []ml.DeviceInfo, splitWeights []float64, embedding, fullOffload bool) string {
	devs := nonCPUGPUs(gpus)
	if len(devs) == 0 {
		return "cpu"
	}
	mode := strings.ToLower(strings.TrimSpace(configuredMode))
	if len(devs) == 1 && !(mode == "tp" && virtualCUDADevicesCount() >= 2) {
		return "single"
	}
	if !fullOffload || embedding || !SupportsTensorParallelArch(modelArch, hasHadamard) || LlamaServerFlashAttention(devs) == ml.FlashAttentionDisabled {
		return "layer"
	}
	if !modelHeadCountsCleanlyDivideWeights(f, splitWeights, len(devs)) {
		return "layer"
	}
	hasExplicitWeights := len(splitWeights) == len(devs)
	switch mode {
	case "layer":
		return "layer"
	case "tp":
		if AreGPUsTensorParallelCapable(devs, false) {
			return "tp"
		}
		return "layer"
	default: // "auto" or ""
		if hasExplicitWeights {
			for _, g := range devs {
				if g.Integrated || (g.P2PCapable != nil && !*g.P2PCapable) {
					return "layer"
				}
			}
			if AreGPUsTensorParallelCapable(devs, false) {
				return "tp"
			}
			return "layer"
		}
		if AreGPUsTensorParallelCapable(devs, true) {
			return "tp"
		}
		return "layer"
	}
}

func ensureCLIArgValue(params []string, flag, value string) []string {
	idx := slices.Index(params, flag)
	if idx >= 0 && idx+1 < len(params) {
		params[idx+1] = value
		return params
	}
	return append(params, flag, value)
}

func appendSplitModeArgs(params []string, launch llamaServerLaunchConfig) []string {
	if launch.opts.MainGPU != nil {
		return appendMainGPUArgs(params, launch.opts)
	}
	if launch.opts.NumGPU == 0 {
		return params
	}
	var splitWeights []float64
	if ts := strings.TrimSpace(launch.config.TensorSplit); ts != "" {
		if parsed, err := ParseTensorSplitWeights(ts); err == nil {
			splitWeights = parsed
		}
	}
	fullOffload := launch.config.GPUOnly || launch.opts.NumGPU < 0 || (launch.modelLayers > 0 && uint64(launch.opts.NumGPU) >= launch.modelLayers)
	resolved := ResolveMultiGPUSplitModeWithWeights(launch.config.SplitMode, launch.modelArch, launch.hasHadamard, launch.metadata, launch.gpus, splitWeights, launch.embedding, fullOffload)
	switch resolved {
	case "tp":
		params = ensureCLIArgValue(params, "-fa", "on")
		if !slices.Contains(params, "-ngl") {
			params = append(params, "-ngl", "all")
		}
		params = ensureCLIArgValue(params, "--fit", "off")
		params = append(params, "--split-mode", "tensor")
	case "layer":
		params = append(params, "--split-mode", "layer")
	default:
		return params
	}
	if len(splitWeights) == len(nonCPUGPUs(launch.gpus)) && len(splitWeights) > 1 {
		params = ensureCLIArgValue(params, "--tensor-split", FormatTensorSplitWeights(splitWeights))
	}
	return params
}

func appendMMProjArgs(params []string, launch llamaServerLaunchConfig) []string {
	if len(launch.projectors) == 0 {
		return params
	}

	params = append(params, "--mmproj", launch.projectors[0])
	if envconfig.LazyMMProj() {
		params = append(params, "--mmproj-lazy")
	}
	if disable, reason := launch.mmprojOffloadDisabled(); disable {
		slog.Info("disabling multimodal projector offload", "reason", reason, "model", launch.modelPath, "projector", launch.projectors[0])
		params = append(params, "--no-mmproj-offload")
	}

	return params
}

func (launch llamaServerLaunchConfig) mmprojOffloadDisabled() (bool, string) {
	if launch.config.GPUOnly || launch.requiresMMProjGPUOffload() {
		return false, ""
	}
	if launch.forceNoMMProjOffload {
		return true, "startup-oom-retry"
	}
	return shouldDisableMMProjOffload(launch.opts, launch.gpus, launch.modelLayers, launch.mmprojMemory)
}

func (launch llamaServerLaunchConfig) requiresMMProjGPUOffload() bool {
	// Gemma3n's MobileNetV5 projector silently produces corrupted image
	// embeddings when it runs on the CPU backend, so keep it on the GPU
	// whenever one is in play.
	return launch.modelArch == "gemma3n" && launch.opts.NumGPU != 0 && len(launch.gpus) > 0
}

func shouldDisableMMProjOffload(opts api.Options, gpus []ml.DeviceInfo, modelLayers, mmprojMemory uint64) (bool, string) {
	if opts.NumGPU == 0 {
		return true, "cpu-only"
	}
	if opts.NumGPU > 0 && modelLayers > 0 && uint64(opts.NumGPU) < modelLayers {
		return true, "partial-text-offload"
	}

	requiredMemory := mmprojMemory + mmprojOffloadHeadroom

	for _, gpu := range gpus {
		memory := gpu.FreeMemory
		if memory == 0 || (gpu.TotalMemory > 0 && gpu.TotalMemory < memory) {
			memory = gpu.TotalMemory
		}
		if memory > 0 && memory < requiredMemory {
			return true, "limited-vram"
		}
	}

	return false, ""
}

// ParseHostKVCacheBytes parses OLLAMA_HOST_KV_CACHE_GB (float GiB, e.g. "16", "0.5", "0")
// into an exact byte budget. Empty or "0" returns 0 (disabled).
func ParseHostKVCacheBytes(rawGB string) (uint64, error) {
	s := strings.TrimSpace(rawGB)
	if s == "" {
		return 0, nil
	}
	// Strip optional trailing "GB" / "GiB" suffix if a user supplied one.
	lower := strings.ToLower(s)
	for _, suf := range []string{"gib", "gb", "g"} {
		if strings.HasSuffix(lower, suf) {
			s = strings.TrimSpace(s[:len(s)-len(suf)])
			break
		}
	}
	gb, err := strconv.ParseFloat(s, 64)
	if err != nil || math.IsNaN(gb) || math.IsInf(gb, 0) || gb < 0 {
		return 0, fmt.Errorf("invalid host_kv_cache_gb %q: must be a non-negative number of GiB", rawGB)
	}
	if gb == 0 {
		return 0, nil
	}
	return uint64(gb * float64(format.GibiByte)), nil
}

func (launch llamaServerLaunchConfig) applyHostKVCacheEnvs(base map[string]string) map[string]string {
	needHostBytes := launch.config.HostKVCacheSet || launch.config.HostKVCacheBytes > 0
	needHostDir := strings.TrimSpace(launch.config.HostKVCacheDir) != ""
	needDigest := strings.TrimSpace(launch.config.ManifestDigest) != ""
	if !needHostBytes && !needHostDir && !needDigest {
		return base
	}
	envs := cloneStringMap(base)
	if needHostBytes {
		envs["OLLAMA_HOST_KV_CACHE_BYTES"] = strconv.FormatUint(launch.config.HostKVCacheBytes, 10)
	}
	if needHostDir {
		envs["OLLAMA_HOST_KV_CACHE_DIR"] = strings.TrimSpace(launch.config.HostKVCacheDir)
	}
	if needDigest {
		envs["OLLAMA_MODEL_DIGEST"] = strings.TrimSpace(launch.config.ManifestDigest)
	}
	return envs
}

func (launch llamaServerLaunchConfig) extraEnvsForStart() map[string]string {
	baseEnvs := launch.applyHostKVCacheEnvs(launch.extraEnvs)
	if launch.config.GPUOnly {
		// server-context.cpp natively measures mmproj memory via mtmd_get_memory_usage()
		// and adds it directly to fit_params_target when --fit gpu-only is active.
		return baseEnvs
	}
	pad, ok := launch.mmprojFitTargetMiB()
	if !ok {
		return baseEnvs
	}

	if existing, ok := baseEnvs[llamaArgFitTargetEnv]; ok {
		existingTarget, err := strconv.ParseUint(existing, 10, 64)
		if err != nil {
			slog.Warn("invalid llama-server fit target", "env", llamaArgFitTargetEnv, "value", existing, "error", err)
			return baseEnvs
		}

		envs := cloneStringMap(baseEnvs)
		envs[llamaArgFitTargetEnv] = strconv.FormatUint(existingTarget+pad, 10)
		return envs
	}

	if _, ok := os.LookupEnv(llamaArgFitTargetEnv); ok {
		// Preserve an inherited user override. SetupLlamaServerCommandEnv
		// will pass it through unless extraEnvs overrides it.
		return baseEnvs
	}

	envs := cloneStringMap(baseEnvs)
	envs[llamaArgFitTargetEnv] = strconv.FormatUint(pad, 10)
	return envs
}

func (launch llamaServerLaunchConfig) mmprojFitTargetMiB() (uint64, bool) {
	if len(launch.projectors) == 0 || launch.mmprojMemory == 0 {
		return 0, false
	}
	if disable, _ := launch.mmprojOffloadDisabled(); disable {
		return 0, false
	}

	requiredMemory := launch.mmprojMemory + mmprojOffloadHeadroom
	return (requiredMemory + bytesPerMiB - 1) / bytesPerMiB, true
}

// mmprojMemoryRequirement is a stopgap until fit accounts for mmproj memory directly.
func mmprojMemoryRequirement(modelPath string, f *gguf.Model, projectors []string) (uint64, error) {
	if len(projectors) == 0 {
		return 0, nil
	}

	if projectors[0] == modelPath {
		if f == nil {
			return 0, errors.New("read inline mmproj metadata: missing model metadata")
		}
		size := f.Tensors().Size("v.", "mm.", "a.")
		if size == 0 {
			return 0, errors.New("read inline mmproj metadata: no projector tensors found")
		}
		return size, nil
	}

	projector, err := LoadModel(projectors[0], 1024)
	if err != nil {
		return 0, fmt.Errorf("read mmproj metadata %q: %w", projectors[0], err)
	}
	size := projector.Tensors().Size()
	if size == 0 {
		return 0, fmt.Errorf("read mmproj metadata %q: no projector tensors found", projectors[0])
	}
	return size, nil
}

func appendJinjaArgs(params []string, config LlamaServerConfig) []string {
	if config.DisableJinja {
		// Go-rendered chat paths send already-rendered prompts through completion
		// endpoints. Override any GGUF chat template so llama-server startup
		// does not parse an unused model template. llama-server still requires a
		// template name, so chatml is a startup-only placeholder and must not be
		// used for request routing.
		return append(params, "--no-jinja", "--chat-template", "chatml")
	}

	return params
}

func appendContextShiftArgs(params []string, opts api.Options, enabled bool) []string {
	if !enabled {
		return params
	}

	params = append(params, "--context-shift")
	if opts.NumKeep > 0 {
		params = append(params, "--keep", strconv.Itoa(opts.NumKeep))
	}

	return params
}

const (
	draftTypeMTP    = "draft-mtp"
	draftTypeEagle3 = "draft-eagle3"
)

func appendDraftArgs(params []string, draftType, draftModelPath string, opts api.Options) []string {
	if draftType == "" && draftModelPath == "" {
		return params
	}
	if opts.DraftNumPredict <= 0 {
		return params
	}

	if draftType != "" {
		params = append(params, "--spec-type", draftType)
	}
	params = append(params, "--spec-draft-n-max", strconv.Itoa(opts.DraftNumPredict))
	if draftType == draftTypeMTP {
		params = append(params, "--spec-draft-backend-sampling")
	}
	if draftModelPath != "" {
		params = append(params, "--spec-draft-model", draftModelPath)
	}
	return params
}

func externalDraftType(path string, shards ...string) (string, error) {
	f, err := LoadModel(path, 1, shards...)
	if err != nil {
		return "", fmt.Errorf("load draft model metadata: %w", err)
	}
	if hasMTPDraft(f) {
		return draftTypeMTP, nil
	}
	if f.KV().Architecture() == "eagle3" {
		return draftTypeEagle3, nil
	}
	return "", nil
}

func hasMTPDraft(f *gguf.Model) bool {
	if f.KV().Uint("nextn_predict_layers") > 0 {
		return true
	}
	return hasLegacyQwenMTPDraft(f.KV().Architecture(), f.Tensors().Items("mtp."))
}

func hasLegacyQwenMTPDraft(arch string, tensors []gguf.TensorInfo) bool {
	switch arch {
	case "qwen35", "qwen35moe":
		return len(tensors) > 0
	default:
		return false
	}
}

// NewLlamaServerRunner creates a new llama-server runner that wraps the upstream llama-server binary.
func NewLlamaServerRunner(
	gpus []ml.DeviceInfo,
	modelPath string,
	f *gguf.Model,
	adapters, projectors []string,
	opts api.Options,
	numParallel int,
	kvCacheType string,
	config LlamaServerConfig,
) (LlamaServer, error) {
	// Check if this is an embedding model
	arch := f.KV().Architecture()
	isEmbedding := f.KV().Has("pooling_type")
	decisionType := f.KV().String("decision.type")

	// Older Ollama-format GGUFs store vision tensors (v.*, mm.*) inline in
	// the main model file rather than in a separate projector layer. When
	// the arch has a llama/compat clip handler, we can point --mmproj at
	// the same file and the in-process shim translates the two views.
	//
	// If we auto-enable --mmproj for an arch whose clip handler doesn't
	// exist yet, upstream's clip loader sees un-translated Ollama tensors
	// and aborts model load. So gate on an explicit allowlist that mirrors
	// the compat layer's clip-side coverage in llama/compat/.
	compatClipArches := map[string]bool{
		"gemma3":          true,
		"gemma4":          true,
		"qwen35":          true,
		"qwen35moe":       true,
		"qwen25vl":        true,
		"qwen3vl":         true,
		"qwen3vlmoe":      true,
		"mistral3":        true,
		"deepseekocr":     true,
		"glmocr":          true,
		"llama4":          true,
		"nemotron_h_omni": true,
		// Add entries as llama/compat grows clip handlers.
	}
	if len(projectors) == 0 &&
		len(f.Tensors().Items("v.")) > 0 &&
		compatClipArches[arch] {
		projectors = []string{modelPath}
	}
	mmprojMemory, err := mmprojMemoryRequirement(modelPath, f, projectors)
	if err != nil {
		return nil, err
	}
	if config.DraftModelPath == "" && hasMTPDraft(f) {
		config.EnableMTP = true
	}

	draftType := ""
	if config.EnableMTP {
		draftType = draftTypeMTP
	}
	if config.DraftModelPath != "" {
		draftType, err = externalDraftType(config.DraftModelPath, config.DraftModelShardPaths...)
		if err != nil {
			return nil, err
		}
	}
	splitModel, err := materializeSplitModels(f.Files(), projectors, config)
	if err != nil {
		return nil, err
	}
	config.DraftModelPath = splitModel.draftModelPath

	gpuLibs := ml.LibraryPaths(gpus)
	status := NewStatusWriter(os.Stderr)

	// memWriter wraps the status writer and parses buffer size lines from llama-server logs
	memWriter := &memoryParsingWriter{inner: status}

	mediaMarker := newLlamaServerMediaMarker()
	extraEnvs := ml.GetDevicesEnv(gpus)
	serverEnvs := make(map[string]string, len(extraEnvs)+1)
	for k, v := range extraEnvs {
		serverEnvs[k] = v
	}
	serverEnvs["LLAMA_MEDIA_MARKER"] = mediaMarker

	launch := llamaServerLaunchConfig{
		modelPath:    splitModel.modelPath,
		modelArch:    arch,
		metadata:     f,
		draftType:    draftType,
		projectors:   slices.Clone(splitModel.projectors),
		mmprojMemory: mmprojMemory,
		modelLayers:  f.KV().BlockCount() + 1,
		hasHadamard:  f.KV().Bool("prism.hadamard"),
		adapters:     slices.Clone(adapters),
		opts:         opts,
		numParallel:  numParallel,
		kvPoolTokens: config.KVPoolTokens,
		kvCacheType:  kvCacheType,
		embedding:    isEmbedding,
		decision:     decisionType != "",
		config:       config,
		gpus:         slices.Clone(gpus),
		gpuLibs:      slices.Clone(gpuLibs),
		extraEnvs:    cloneStringMap(serverEnvs),
	}

	s := &llamaServerRunner{
		client:           newLlamaServerHTTPClient(),
		status:           status,
		options:          opts,
		modelPath:        modelPath,
		displayName:      strings.TrimSpace(config.DisplayName),
		replicaID:        config.ReplicaID,
		splitDirs:        splitModel.dirs,
		mediaMarker:      mediaMarker,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
		gpus:             gpus,
		metadata:         f,
		totalLayers:      f.KV().BlockCount() + 1,
		rawEmbeddings:    legacyEmbeddingsWereRaw(f.KV()),
		sem:              semaphore.NewWeighted(int64(numParallel)),
		launch:           launch,
		output:           memWriter,
	}
	// Point the memory parsing writer at this runner so values are updated as logs stream in
	memWriter.runner = s

	if err := s.startProcess(); err != nil {
		_ = s.removeSplitDirs()
		msg := s.lastErrMsg()
		return nil, fmt.Errorf("error starting llama-server: %v %s", err, msg)
	}

	return s, nil
}

func cloneStringMap(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func legacyEmbeddingsWereRaw(kv *gguf.Metadata) bool {
	arch := kv.Architecture()
	if !kv.Has("pooling_type") {
		return false
	}

	// Legacy /api/embeddings returned runner output, so preserve only old raw embed paths.
	switch arch {
	case "bert":
		if kv.String("tokenizer.ggml.model", "bert") != "bert" {
			return true
		}
		return !kv.Bool("normalize_embeddings", true)
	case "nomic-bert", "nomic-bert-moe":
		return !kv.Bool("normalize_embeddings", false)
	case "gemma3", "gemma-embedding", "qwen3":
		return false
	default:
		return false
	}
}

func (s *llamaServerRunner) startProcess() error {
	cmd, port, err := startLlamaServer(s.launch, s.output)
	if err != nil {
		return err
	}

	s.cmd = cmd
	s.port = port
	s.done = make(chan struct{})
	s.doneErr = nil
	s.loadStart = time.Now()
	s.startLoadTracking(s.loadStart)

	// Reap subprocess when it exits.
	go func(cmd *exec.Cmd, done chan struct{}) {
		err := cmd.Wait()
		if s.output != nil {
			s.output.Flush()
		}
		s.doneErr = err
		if msg := s.lastErrMsg(); err != nil && msg != "" {
			slog.Error("llama-server terminated", "error", err, "exit", ExitStatusFromError(err))
			s.doneErr = errors.New(msg)
		}
		close(done)
	}(s.cmd, s.done)

	return nil
}

func imageTokenServerArgs(modelArch string) []string {
	switch modelArch {
	case "qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe":
		// Upstream mtmd warns that Qwen-VL needs at least 1024 image tokens for
		// correct grounding/counting behavior; the GGUF metadata default is too low.
		return []string{"--image-min-tokens", "1024"}
	case "gemma-embedding2":
		// The reference processor resizes every image to its 280-token budget;
		// mtmd's Gemma 4 default keeps small images as small as 70 tokens.
		return []string{"--image-min-tokens", "280", "--image-max-tokens", "280"}
	default:
		return nil
	}
}

// Load waits for llama-server to finish loading the model. llama-server loads
// the model at startup and auto-detects GPU layers, so this just waits for
// health to report ready. The scheduler handles full-fit preflight for
// llama-server before this point.
func (s *llamaServerRunner) modelLabel() string {
	if s.displayName != "" {
		if s.replicaID > 1 {
			return fmt.Sprintf("%s#%d", s.displayName, s.replicaID)
		}
		return s.displayName
	}
	return s.modelPath
}

func (s *llamaServerRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	slog.Info("loading model via llama-server", "model", s.modelLabel())

	if err := s.WaitUntilRunning(ctx); err != nil {
		retried, retryErr := s.retryWithMMProjCPUOffload(err)
		if retryErr != nil {
			return nil, retryErr
		}
		if !retried {
			return nil, err
		}
		if err := s.WaitUntilRunning(ctx); err != nil {
			return nil, fmt.Errorf("llama-server startup failed after projector CPU offload retry: %w", err)
		}
	}
	if err := s.removeSplitDirs(); err != nil {
		slog.Debug("split GGUF alias cleanup deferred until runner shutdown", "error", err)
	}

	s.syncAuthoritativeVRAMStatus(ctx)

	if err := s.verifyGPUOnlyLoad(); err != nil {
		_ = s.stopProcess()
		return nil, err
	}
	if fp := s.FittedParallel(); fp > 0 && fp < max(s.launch.numParallel, 1) {
		s.sem = semaphore.NewWeighted(int64(fp))
	}

	// Verify that buffer size parsing captured GPU allocations.
	// If parsing failed (e.g., llama-server log format changed), warn so the
	// issue is visible in logs when users report problems.
	if len(s.gpus) > 0 && !s.hasParsedVRAM() {
		slog.Warn("llama-server VRAM tracking: no per-device buffer sizes were parsed from "+
			"llama-server logs. VRAM accounting will be inaccurate. This may indicate a "+
			"change in llama-server's log format — check for 'buffer size' lines in the output.",
			"model", s.modelPath, "gpus", len(s.gpus))
	}

	if s.options.MainGPU != nil && *s.options.MainGPU >= 0 && *s.options.MainGPU < len(gpus) {
		return []ml.DeviceID{gpus[*s.options.MainGPU].DeviceID}, nil
	}

	// Return device IDs for all GPUs when llama-server manages layer placement itself.
	deviceIDs := make([]ml.DeviceID, len(gpus))
	for i, g := range gpus {
		deviceIDs[i] = g.DeviceID
	}

	return deviceIDs, nil
}

func (s *llamaServerRunner) retryWithMMProjCPUOffload(loadErr error) (bool, error) {
	if !s.shouldRetryMMProjCPUOffload(loadErr) {
		return false, nil
	}

	slog.Warn("llama-server startup failed with projector GPU offload; retrying with projector CPU offload", "model", s.modelPath, "error", loadErr)
	s.mmprojOffloadOOMRetried = true
	s.launch.forceNoMMProjOffload = true

	if err := s.stopProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error stopping failed process: %v", loadErr, err)
	}
	s.resetLoadAccounting()

	if err := s.startProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error starting retry: %v", loadErr, err)
	}
	return true, nil
}

func (s *llamaServerRunner) verifyGPUOnlyLoad() error {
	if !s.launch.config.GPUOnly {
		return nil
	}
	s.memoryMu.RLock()
	totalLayers := s.totalLayers
	gpuLayers := s.gpuLayers
	overflow := s.gpuLayerOverflow
	memTotal := s.memTotal
	memGPU := s.memGPU
	s.memoryMu.RUnlock()

	if overflow > 0 || (totalLayers > 0 && gpuLayers < totalLayers) {
		var freeVRAM uint64
		for _, g := range s.gpus {
			freeVRAM += g.FreeMemory
		}
		return api.StatusError{
			StatusCode: http.StatusInsufficientStorage,
			ErrorMessage: fmt.Sprintf(
				"OLLAMA_GPU_ONLY: partial CPU offload detected (%d/%d layers on GPU, %d overflowing; required VRAM: %s, allocated GPU VRAM: %s, available GPU VRAM: %s)",
				gpuLayers, totalLayers, overflow,
				format.HumanBytes2(memTotal),
				format.HumanBytes2(memGPU),
				format.HumanBytes2(freeVRAM),
			),
		}
	}
	return nil
}

func (s *llamaServerRunner) shouldRetryMMProjCPUOffload(err error) bool {
	if s.launch.config.GPUOnly {
		return false
	}
	if err == nil || s.mmprojOffloadOOMRetried || !IsOutOfMemory(err) || len(s.launch.projectors) == 0 {
		return false
	}
	if s.launch.requiresMMProjGPUOffload() {
		return false
	}
	// llama-server --fit can select a text-layer placement that fits before
	// mtmd/CLIP allocates the multimodal projector. Retry once with the
	// projector on CPU so the scheduler can keep the text model placement.
	disabled, _ := s.launch.mmprojOffloadDisabled()
	return !disabled
}

func (s *llamaServerRunner) resetLoadAccounting() {
	s.memoryMu.Lock()
	defer s.memoryMu.Unlock()

	s.memTotal = 0
	s.memGPU = 0
	s.memModelFileBacked = 0
	s.memCPUMappedModel = 0
	s.gpuLayers = 0
	s.totalLayers = 0
	s.gpuLayerOverflow = 0
	s.fittedNumCtx = 0
	s.fittedNumParallel = 0
	s.authoritativeVRAMSynced = false
	s.vmmUnmappedDelta = 0
	if s.output != nil {
		clear(s.output.buffers)
		s.output.pendingLine = nil
		s.output.inSpeculativeInit = false
	}
	for k := range s.vramByDevice {
		delete(s.vramByDevice, k)
	}
	for k := range s.systemFreeAtLoad {
		delete(s.systemFreeAtLoad, k)
	}
	if s.status != nil {
		s.status.SetLastError("")
	}
	s.startedLogged.Store(false)
}

func (s *llamaServerRunner) hasParsedVRAM() bool {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	return len(s.vramByDevice) > 0
}

func (s *llamaServerRunner) startLoadTracking(t time.Time) {
	if s == nil {
		return
	}
	s.loadTracking.Store(true)
	s.noteLoadActivity(t)
}

func (s *llamaServerRunner) stopLoadTracking() {
	if s == nil {
		return
	}
	s.loadTracking.Store(false)
}

func (s *llamaServerRunner) noteLoadActivity(t time.Time) {
	if s == nil || t.IsZero() {
		return
	}
	if !s.loadTracking.Load() {
		return
	}

	ns := t.UnixNano()
	for {
		prev := s.loadActivity.Load()
		if ns <= prev {
			return
		}
		if s.loadActivity.CompareAndSwap(prev, ns) {
			return
		}
	}
}

func (s *llamaServerRunner) lastLoadActivity() time.Time {
	if s == nil {
		return time.Time{}
	}
	if ns := s.loadActivity.Load(); ns > 0 {
		return time.Unix(0, ns)
	}
	return time.Time{}
}

// getServerStatus checks llama-server's /health endpoint.
// llama-server returns {"status":"ok"}, {"status":"loading model"}, or {"status":"error"}.
func (s *llamaServerRunner) getServerStatus(ctx context.Context) (ServerStatus, error) {
	if s.HasExited() {
		msg := s.lastErrMsg()
		return ServerStatusError, fmt.Errorf("llama-server process no longer running: %s", msg)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/health", s.port), nil)
	if err != nil {
		return ServerStatusError, fmt.Errorf("error creating health request: %v", err)
	}

	resp, err := s.httpClient().Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return ServerStatusNotResponding, errors.New("server not responding")
		}
		if strings.Contains(err.Error(), "connection refused") {
			return ServerStatusNotResponding, errors.New("connection refused")
		}
		return ServerStatusError, fmt.Errorf("health resp: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return ServerStatusError, fmt.Errorf("read health response: %w", err)
	}

	// llama-server returns {"status":"ok"}, {"status":"loading model"}, {"status":"error", ...}
	var result struct {
		Status string `json:"status"`
		Error  *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return ServerStatusError, fmt.Errorf("health unmarshal: %w", err)
	}

	switch result.Status {
	case "ok":
		return ServerStatusReady, nil
	case "loading model":
		return ServerStatusLoadingModel, nil
	case "no slot available":
		return ServerStatusNoSlotsAvailable, nil
	default:
		if result.Error != nil {
			switch strings.ToLower(strings.TrimSpace(result.Error.Message)) {
			case "loading model":
				return ServerStatusLoadingModel, nil
			case "no slot available":
				return ServerStatusNoSlotsAvailable, nil
			}
		}
		return ServerStatusError, fmt.Errorf("llama-server error: %s", string(body))
	}
}

func (s *llamaServerRunner) getServerStatusRetry(ctx context.Context) (ServerStatus, error) {
	var retries int
	for {
		status, err := s.getServerStatus(ctx)
		if err != nil {
			return status, err
		}
		if status == ServerStatusNoSlotsAvailable {
			if retries >= 10 {
				return status, fmt.Errorf("no slots available after %d retries", retries)
			}
			time.Sleep(5 * time.Millisecond)
			retries++
			continue
		}
		return status, nil
	}
}

func (s *llamaServerRunner) Ping(ctx context.Context) error {
	_, err := s.getServerStatus(ctx)
	if err != nil {
		slog.Debug("llama-server unhealthy", "error", err)
	}
	return err
}

func (s *llamaServerRunner) WaitUntilRunning(ctx context.Context) error {
	s.startLoadTracking(time.Now())
	defer s.stopLoadTracking()

	stallTimeout := envconfig.LoadTimeout()
	lastActivity := s.lastLoadActivity()
	if lastActivity.IsZero() {
		lastActivity = s.loadStart
	}
	if lastActivity.IsZero() {
		lastActivity = time.Now()
	}
	loadDeadline := lastActivity.Add(stallTimeout)

	if s.startedLogged.Load() && !s.HasExited() {
		return nil
	}
	slog.Info("waiting for llama-server to start responding", "model", s.modelLabel())
	var lastStatus ServerStatus = -1

	for {
		select {
		case <-ctx.Done():
			slog.Warn("client connection closed before llama-server finished loading, aborting load")
			return fmt.Errorf("timed out waiting for llama-server to start: %w", ctx.Err())
		case <-s.done:
			if msg := s.lastErrMsg(); msg != "" {
				if s.doneErr == nil {
					return fmt.Errorf("llama-server process has terminated: %s", msg)
				}
				if s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0 {
					return fmt.Errorf("llama-server process has terminated: %s: %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
				}
				if exit := ExitStatusFromError(s.doneErr); exit.Known() {
					return fmt.Errorf("llama-server process has terminated: %s: %s", exit, msg)
				}
				return fmt.Errorf("llama-server process has terminated: %w: %s", s.doneErr, msg)
			}
			if s.doneErr == nil {
				if s.cmd != nil && s.cmd.ProcessState != nil {
					return fmt.Errorf("llama-server process has terminated: %s", ExitStatus(s.cmd.ProcessState.ExitCode()))
				}
				return errors.New("llama-server process has terminated")
			}
			if exit := ExitStatusFromError(s.doneErr); exit.Known() {
				return fmt.Errorf("llama-server process has terminated: %s", exit)
			}
			return fmt.Errorf("llama-server process has terminated: %w", s.doneErr)
		default:
		}

		if activity := s.lastLoadActivity(); activity.After(lastActivity) {
			lastActivity = activity
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		if time.Now().After(loadDeadline) {
			msg := s.lastErrMsg()
			return fmt.Errorf("timed out waiting for llama-server to start - %s", msg)
		}

		if s.HasExited() {
			msg := s.lastErrMsg()
			return fmt.Errorf("llama-server process no longer running: %s", msg)
		}

		pollCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		status, statusErr := s.getServerStatus(pollCtx)
		cancel()

		statusChanged := lastStatus != status
		if statusChanged && status != ServerStatusReady {
			slog.Info("waiting for llama-server to become available", "status", status)
		}
		if statusChanged && status == ServerStatusLoadingModel {
			lastActivity = time.Now()
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		switch status {
		case ServerStatusReady:
			if s.status != nil {
				s.status.SetLastError("")
			}
			if s.startedLogged.CompareAndSwap(false, true) {
				var elapsed float64
				if !s.loadStart.IsZero() {
					elapsed = time.Since(s.loadStart).Seconds()
				}
				slog.Info(fmt.Sprintf("llama-server started in %0.2f seconds", elapsed), "model", s.modelLabel())
			}
			return nil
		case ServerStatusError:
			msg := s.lastErrMsg()
			if isRecoverableOutOfMemoryMessage(msg) || isRecoverableOutOfMemory(statusErr) {
				lastStatus = status
				time.Sleep(time.Millisecond * 250)
				continue
			}
			if IsOutOfMemoryMessage(msg) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %s", msg)
			}
			if IsOutOfMemory(statusErr) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %w", statusErr)
			}
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		default:
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		}
	}
}

func (s *llamaServerRunner) lastErrMsg() string {
	if s.status == nil {
		return ""
	}
	return s.status.LastError()
}

// llamaServerCompletionRequest is the request format for llama-server's POST /completion endpoint.
type llamaServerCompletionRequest struct {
	Prompt          any             `json:"prompt"`
	Stream          bool            `json:"stream"`
	CachePrompt     bool            `json:"cache_prompt"`
	NPredict        int             `json:"n_predict,omitempty"`
	NKeep           int             `json:"n_keep,omitempty"`
	Temperature     float32         `json:"temperature"`
	TopK            int             `json:"top_k"`
	TopP            float32         `json:"top_p"`
	MinP            float32         `json:"min_p"`
	Stop            []string        `json:"stop,omitempty"`
	RepeatPenalty   float32         `json:"repeat_penalty"`
	RepeatLastN     int             `json:"repeat_last_n"`
	FreqPenalty     float32         `json:"frequency_penalty"`
	PresPenalty     float32         `json:"presence_penalty"`
	TypicalP        float32         `json:"typical_p,omitempty"`
	Seed            int             `json:"seed"`
	Grammar         string          `json:"grammar,omitempty"`
	JsonSchema      json.RawMessage `json:"json_schema,omitempty"`
	NProbs          int             `json:"n_probs,omitempty"`
	PreservedTokens []string        `json:"preserved_tokens,omitempty"`
	TimingsPerToken bool            `json:"timings_per_token,omitempty"`
}

// schemaGrammars caches the grammars llama-server derives from JSON schemas,
// most recently used first. The conversion depends only on the llama-server
// build, which is fixed for the process, so entries are shared by every
// runner and never expire.
var schemaGrammars = struct {
	sync.Mutex
	entries map[string]*list.Element
	order   list.List
}{entries: map[string]*list.Element{}}

const schemaGrammarsSize = 64

type schemaGrammar struct {
	schema, grammar string
}

// schemaGrammar converts a JSON schema to GBNF with llama-server's own
// converter. An empty completion evaluates and generates nothing, but its
// final response still reports the grammar the schema was converted to.
func (s *llamaServerRunner) schemaGrammar(ctx context.Context, schema json.RawMessage) (string, error) {
	key := string(schema)
	schemaGrammars.Lock()
	if e, ok := schemaGrammars.entries[key]; ok {
		schemaGrammars.order.MoveToFront(e)
		schemaGrammars.Unlock()
		return e.Value.(*schemaGrammar).grammar, nil
	}
	schemaGrammars.Unlock()

	body, err := json.Marshal(struct {
		Prompt         [][]int         `json:"prompt"`
		NPredict       int             `json:"n_predict"`
		JsonSchema     json.RawMessage `json:"json_schema"`
		ResponseFields []string        `json:"response_fields"`
	}{Prompt: [][]int{{}}, JsonSchema: schema, ResponseFields: []string{"generation_settings/grammar"}})
	if err != nil {
		return "", fmt.Errorf("failed to marshal grammar request: %v", err)
	}
	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating grammar request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")
	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		return "", fmt.Errorf("llama-server grammar request failed: %v", err)
	}
	defer res.Body.Close()
	resBody, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server grammar response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(resBody)}
	}
	var lsRes struct {
		Grammar string `json:"generation_settings/grammar"`
	}
	if err := json.Unmarshal(resBody, &lsRes); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server grammar response: %v", err)
	}
	if lsRes.Grammar == "" {
		return "", errors.New("llama-server returned no grammar for the schema")
	}

	schemaGrammars.Lock()
	defer schemaGrammars.Unlock()
	if _, ok := schemaGrammars.entries[key]; !ok {
		if schemaGrammars.order.Len() == schemaGrammarsSize {
			oldest := schemaGrammars.order.Back()
			delete(schemaGrammars.entries, oldest.Value.(*schemaGrammar).schema)
			schemaGrammars.order.Remove(oldest)
		}
		schemaGrammars.entries[key] = schemaGrammars.order.PushFront(&schemaGrammar{schema: key, grammar: lsRes.Grammar})
	}
	return lsRes.Grammar, nil
}

func llamaServerPreservedTokens(parserTokens []string, toolCallTag string) []string {
	tokens := append([]string{}, parserTokens...)
	tokens = append(tokens, llamaServerPreservedTokensForToolTag(toolCallTag)...)
	return tokens
}

// llama-server only preserves strings that tokenize to one special token. Some
// Go templates use a parser tag like "[TOOL_CALLS][", where the first segment
// is the special token and the trailing "[" is regular JSON punctuation.
func llamaServerPreservedTokensForToolTag(tag string) []string {
	if tag == "" || tag == "{" || tag == "[" {
		return nil
	}

	if token := leadingSpecialTokenCandidate(tag); token != "" {
		return []string{token}
	}

	return []string{tag}
}

func leadingSpecialTokenCandidate(tag string) string {
	if len(tag) == 0 {
		return ""
	}

	var close byte
	switch tag[0] {
	case '[':
		close = ']'
	case '<':
		close = '>'
	default:
		return ""
	}

	end := strings.IndexByte(tag, close)
	if end <= 0 {
		return ""
	}

	return tag[:end+1]
}

// llamaServerMultimodalPrompt is used when images are present.
// llama-server's /completion endpoint accepts this as the "prompt" field.
type llamaServerMultimodalPrompt struct {
	PromptString   string   `json:"prompt_string"`
	MultimodalData []string `json:"multimodal_data"`
}

// llamaServerCompletionResponse is the response format from llama-server's /completion endpoint.
type llamaServerCompletionResponse struct {
	Content                 string                 `json:"content"`
	Stop                    bool                   `json:"stop"`
	StopType                string                 `json:"stop_type"`
	Timings                 llamaServerTimings     `json:"timings"`
	CompletionProbabilities []llamaServerTokenProb `json:"completion_probabilities"`
	Error                   any                    `json:"error"`
}

type llamaServerChatChoice struct {
	Delta struct {
		Content          string `json:"content"`
		ReasoningContent string `json:"reasoning_content"`
		ToolCalls        []struct {
			Index    int    `json:"index"`
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	} `json:"delta"`
	FinishReason *string `json:"finish_reason"`
	Logprobs     struct {
		Content []llamaServerTokenProb `json:"content"`
	} `json:"logprobs"`
}

type llamaServerChatResponse struct {
	Choices []llamaServerChatChoice `json:"choices"`
	Timings llamaServerTimings      `json:"timings"`
	Error   any                     `json:"error"`
}

type llamaServerTimings struct {
	CacheN    *int    `json:"cache_n"`
	PromptN   int     `json:"prompt_n"`
	PromptMS  float64 `json:"prompt_ms"`
	PredictN  int     `json:"predicted_n"`
	PredictMS float64 `json:"predicted_ms"`
}

func (t llamaServerTimings) promptEvalCount() int {
	if t.CacheN == nil {
		return t.PromptN
	}
	return *t.CacheN + t.PromptN
}

type llamaServerApplyTemplateResponse struct {
	Prompt string `json:"prompt"`
	Error  any    `json:"error"`
}

type llamaServerTokenProb struct {
	Token       string                 `json:"token"`
	Logprob     float64                `json:"logprob"`
	Prob        float64                `json:"prob"`
	TopLogprobs []llamaServerTokenProb `json:"top_logprobs"`
	TopProbs    []llamaServerTokenProb `json:"top_probs"`
}

func (s *llamaServerRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	slog.Debug("llama-server completion request", "media", len(req.Media), "prompt_len", len(req.Prompt))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	if err := s.sem.Acquire(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting completion request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)

	effCtx := s.effectiveRequestNumCtx(req.Options.NumCtx)
	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, effCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	prompt, err := s.completionPromptForRequest(ctx, req)
	if err != nil {
		return err
	}

	// Build the llama-server request
	lsReq := llamaServerCompletionRequest{
		Prompt:          prompt,
		Stream:          true,
		CachePrompt:     true,
		NPredict:        req.Options.NumPredict,
		NKeep:           req.Options.NumKeep,
		Temperature:     req.Options.Temperature,
		TopK:            req.Options.TopK,
		TopP:            req.Options.TopP,
		MinP:            req.Options.MinP,
		Stop:            req.Options.Stop,
		RepeatPenalty:   req.Options.RepeatPenalty,
		RepeatLastN:     llamaServerRepeatLastN(req.Options.RepeatLastN, effCtx),
		FreqPenalty:     req.Options.FrequencyPenalty,
		PresPenalty:     req.Options.PresencePenalty,
		TypicalP:        req.Options.TypicalP,
		Seed:            req.Options.Seed,
		PreservedTokens: llamaServerPreservedTokens(req.PreservedTokens, req.ToolCallTag),
	}

	if req.Logprobs {
		lsReq.NProbs = max(req.TopLogprobs, 1)
	}

	// Handle format: pass JSON schema directly to llama-server, or use grammar
	if len(req.Format) > 0 {
		switch string(req.Format) {
		case `null`, `""`:
			// not set
		case `"json"`:
			lsReq.Grammar = grammarJSON
		default:
			if req.Format[0] == '{' {
				lsReq.JsonSchema = req.Format
			} else {
				return fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", req.Format)
			}
		}
	}

	// A format on a thinking response applies after the closing string, which
	// only a grammar of our own can express, so a schema is converted first.
	if len(req.ThinkingClose) > 0 && (lsReq.Grammar != "" || lsReq.JsonSchema != nil) {
		if lsReq.Grammar == "" {
			grammar, err := s.schemaGrammar(ctx, lsReq.JsonSchema)
			if err != nil {
				return err
			}
			lsReq.Grammar, lsReq.JsonSchema = grammar, nil
		}
		lsReq.Grammar = thinkingGrammar(req.ThinkingClose, lsReq.Grammar)
	}

	// Convert media: replace Ollama's stable [img-N] markers with the per-process
	// llama-server media marker and package the matching payloads as base64.
	if len(req.Media) > 0 {
		promptStr := lsReq.Prompt.(string)
		var mediaData []string
		for _, media := range req.Media {
			marker := fmt.Sprintf("[img-%d]", media.ID)
			promptStr = strings.Replace(promptStr, marker, s.llamaServerMediaMarker(), 1)
			data, err := llamaServerMediaBytes(media.Data)
			if err != nil {
				return err
			}
			mediaData = append(mediaData, base64.StdEncoding.EncodeToString(data))
		}
		lsReq.Prompt = llamaServerMultimodalPrompt{
			PromptString:   promptStr,
			MultimodalData: mediaData,
		}
	}

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return fmt.Errorf("failed to marshal completion request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return fmt.Errorf("error creating completion request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return err
		}
		slog.Error("llama-server completion error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	// Parse SSE stream from llama-server. Delay the final Done callback until
	// after the response body is closed because routes may tokenize from that
	// callback to build the final Generate context.
	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	var lastToken string
	var tokenRepeat int
	var finalResp CompletionResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}

			var lsResp llamaServerCompletionResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server response: %v", err)
			}
			if lsResp.Error != nil {
				return llamaServerStreamEventError("completion", evt)
			}

			// Token repeat detection
			switch {
			case strings.TrimSpace(lsResp.Content) == lastToken:
				tokenRepeat++
			default:
				lastToken = strings.TrimSpace(lsResp.Content)
				tokenRepeat = 0
			}
			if tokenRepeat > 100 {
				slog.Debug("prediction aborted, token repeat limit reached")
				return fmt.Errorf("prediction aborted, token repeat limit reached")
			}

			if lsResp.Content != "" && !lsResp.Stop {
				fn(CompletionResponse{
					Content:  lsResp.Content,
					Logprobs: convertLogprobs(lsResp.CompletionProbabilities, req.TopLogprobs > 0),
				})
			}

			if lsResp.Stop {
				doneReason := DoneReasonStop
				if lsResp.StopType == "limit" {
					doneReason = DoneReasonLength
				}

				finalResp = CompletionResponse{
					Content:               lsResp.Content,
					Done:                  true,
					DoneReason:            doneReason,
					PromptEvalCount:       lsResp.Timings.promptEvalCount(),
					PromptEvalCachedCount: lsResp.Timings.CacheN,
					PromptEvalDuration:    time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond)),
					EvalCount:             lsResp.Timings.PredictN,
					EvalDuration:          time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond)),
				}
				hasFinalResp = true
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		for scanner.Scan() {
		}

		if err := scanner.Err(); err != nil {
			if err := llamaServerStreamLimitError("response", err); err != nil {
				return err
			}
			return fmt.Errorf("error reading llama-server response: %v", err)
		}

		if err := res.Body.Close(); err != nil {
			return fmt.Errorf("error closing llama-server response: %v", err)
		}

		fn(finalResp)
		return nil
	}

	return s.streamIncompleteError(ctx, "response", scanner)
}

func (s *llamaServerRunner) streamIncompleteError(ctx context.Context, label string, scanner *bufio.Scanner) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := scanner.Err(); err != nil {
		if err := llamaServerStreamLimitError(label, err); err != nil {
			return err
		}
		if strings.Contains(err.Error(), "unexpected EOF") || strings.Contains(err.Error(), "forcibly closed") {
			s.Close()
			msg := s.lastErrMsg()
			if msg == "" {
				msg = err.Error()
			}
			return fmt.Errorf("an error was encountered while running the model: %s", msg)
		}
		return fmt.Errorf("error reading llama-server %s: %v", label, err)
	}

	// Report the incomplete stream without attaching logs that may belong
	// to another request.
	return errors.New("llama-server stream ended without a final response")
}

func llamaServerStreamEventError(operation string, event []byte) error {
	msg := extractLlamaServerErrorMessage(event)
	if msg == "" {
		msg = string(event)
	}
	return fmt.Errorf("llama-server %s error: %s", operation, msg)
}

func llamaServerStreamLimitError(label string, err error) error {
	if !strings.Contains(err.Error(), "token too long") {
		return nil
	}

	return fmt.Errorf("llama-server %s stream event exceeded %d MB limit", label, llamaServerStreamMaxBufferSize/(1000*1000))
}

func (s *llamaServerRunner) statusErrorMessage(body []byte) string {
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = strings.TrimSpace(string(body))
	}
	statusMsg := s.lastErrMsg()
	if statusMsg == "" {
		return errMsg
	}

	if IsOutOfMemoryMessage(statusMsg) && !strings.Contains(strings.ToLower(errMsg), strings.ToLower(statusMsg)) {
		return strings.TrimSpace(errMsg + "\n" + statusMsg)
	}

	return errMsg
}

// convertLogprobs converts llama-server's completion_probabilities to Ollama's Logprob format.
// includeTop controls whether top alternatives are included in the output.
func convertLogprobs(probs []llamaServerTokenProb, includeTop bool) []Logprob {
	if len(probs) == 0 {
		return nil
	}
	result := make([]Logprob, len(probs))
	for i, p := range probs {
		// llama-server uses "logprob" for log-probs mode, "prob" for sampling-probs mode
		logprob := p.Logprob
		if logprob == 0 && p.Prob != 0 {
			logprob = p.Prob // Use whichever is set
		}
		result[i] = Logprob{
			TokenLogprob: TokenLogprob{
				Token:   p.Token,
				Logprob: logprob,
			},
		}

		if !includeTop {
			continue
		}

		// Convert top logprobs (could be top_logprobs or top_probs depending on mode)
		topProbs := p.TopLogprobs
		if len(topProbs) == 0 {
			topProbs = p.TopProbs
		}
		for _, tp := range topProbs {
			tl := tp.Logprob
			if tl == 0 && tp.Prob != 0 {
				tl = tp.Prob
			}
			result[i].TopLogprobs = append(result[i].TopLogprobs, TokenLogprob{
				Token:   tp.Token,
				Logprob: tl,
			})
		}
	}
	return result
}

func (s *llamaServerRunner) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	data, err := s.llamaServerChatRequest(req, false)
	if err != nil {
		return "", err
	}

	body, err := json.Marshal(data)
	if err != nil {
		return "", fmt.Errorf("failed to marshal chat template request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/apply-template", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating chat template request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return "", err
		}
		return "", fmt.Errorf("llama-server apply-template error: %w", err)
	}
	defer res.Body.Close()

	bodyBytes, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server template response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	var lsResp llamaServerApplyTemplateResponse
	if err := json.Unmarshal(bodyBytes, &lsResp); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server template response: %v", err)
	}
	if lsResp.Error != nil {
		return "", fmt.Errorf("llama-server template error: %v", lsResp.Error)
	}

	return lsResp.Prompt, nil
}

func (s *llamaServerRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	slog.Debug("llama-server chat request", "messages", len(req.Messages), "tools", len(req.Tools))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	if err := s.sem.Acquire(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting chat request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)

	effCtx := s.effectiveRequestNumCtx(req.Options.NumCtx)
	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, effCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	if s.requestDisablesShift(req.Shift, req.Options.NumCtx, effCtx) {
		prompt, err := s.ApplyChatTemplate(ctx, req)
		if err != nil {
			return err
		}
		tokens, err := s.tokenize(ctx, prompt, true)
		if err != nil {
			return err
		}
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, effCtx, len(tokens))
		if err != nil {
			return err
		}
	}

	lsReq, err := s.llamaServerChatRequest(req, true)
	if err != nil {
		return err
	}

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return fmt.Errorf("failed to marshal chat request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return fmt.Errorf("error creating chat request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return err
		}
		slog.Error("llama-server chat error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	toolCalls := map[int]*llamaServerToolCallAccumulator{}
	var finalResp ChatResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}
			if bytes.Equal(evt, []byte("[DONE]")) {
				continue
			}

			var lsResp llamaServerChatResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server chat response: %v", err)
			}
			if lsResp.Error != nil {
				return llamaServerStreamEventError("chat", evt)
			}
			if len(lsResp.Choices) == 0 {
				continue
			}

			choice := lsResp.Choices[0]
			resp := ChatResponse{
				Message: api.Message{
					Role:     "assistant",
					Content:  choice.Delta.Content,
					Thinking: choice.Delta.ReasoningContent,
				},
				Logprobs: convertLogprobs(choice.Logprobs.Content, req.TopLogprobs > 0),
			}

			for _, tc := range choice.Delta.ToolCalls {
				acc := toolCalls[tc.Index]
				if acc == nil {
					acc = &llamaServerToolCallAccumulator{index: tc.Index}
					toolCalls[tc.Index] = acc
				}
				acc.id += tc.ID
				if tc.Function.Name != "" {
					acc.name += tc.Function.Name
				}
				acc.arguments += tc.Function.Arguments
			}

			if choice.FinishReason != nil {
				doneReason := DoneReasonStop
				if *choice.FinishReason == "length" {
					doneReason = DoneReasonLength
				}

				resp.Done = true
				resp.DoneReason = doneReason
				resp.PromptEvalCount = lsResp.Timings.promptEvalCount()
				resp.PromptEvalCachedCount = lsResp.Timings.CacheN
				resp.PromptEvalDuration = time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond))
				resp.EvalCount = lsResp.Timings.PredictN
				resp.EvalDuration = time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond))
				toolCalls, err := accumulatedToolCalls(toolCalls)
				if err != nil {
					return err
				}
				resp.Message.ToolCalls = toolCalls
				finalResp = resp
				hasFinalResp = true
				break
			}

			if resp.Message.Content != "" || resp.Message.Thinking != "" || len(resp.Logprobs) > 0 {
				fn(resp)
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		for scanner.Scan() {
		}

		if err := scanner.Err(); err != nil {
			if err := llamaServerStreamLimitError("chat response", err); err != nil {
				return err
			}
			return fmt.Errorf("error reading llama-server chat response: %v", err)
		}

		if err := res.Body.Close(); err != nil {
			return fmt.Errorf("error closing llama-server chat response: %v", err)
		}

		fn(finalResp)
		return nil
	}

	return s.streamIncompleteError(ctx, "chat response", scanner)
}

type llamaServerToolCallAccumulator struct {
	index     int
	id        string
	name      string
	arguments string
}

type llamaServerChatToolCall struct {
	ID       string `json:"id,omitempty"`
	Index    int    `json:"index"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func accumulatedToolCalls(accs map[int]*llamaServerToolCallAccumulator) ([]api.ToolCall, error) {
	if len(accs) == 0 {
		return nil, nil
	}

	maxIndex := 0
	for index := range accs {
		maxIndex = max(maxIndex, index)
	}

	toolCalls := make([]api.ToolCall, 0, len(accs))
	for index := 0; index <= maxIndex; index++ {
		acc := accs[index]
		if acc == nil {
			continue
		}

		var args api.ToolCallFunctionArguments
		if strings.TrimSpace(acc.arguments) != "" {
			if err := json.Unmarshal([]byte(acc.arguments), &args); err != nil {
				return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: %w", acc.name, err)
			}
		}

		toolCalls = append(toolCalls, api.ToolCall{
			ID: acc.id,
			Function: api.ToolCallFunction{
				Index:     acc.index,
				Name:      acc.name,
				Arguments: args,
			},
		})
	}

	return toolCalls, nil
}

func (s *llamaServerRunner) llamaServerChatRequest(req ChatRequest, stream bool) (map[string]any, error) {
	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	messages := make([]map[string]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		converted, err := llamaServerChatMessage(MessageFromAPI(msg))
		if err != nil {
			return nil, err
		}
		messages = append(messages, converted)
	}

	body := map[string]any{
		"messages":          messages,
		"stream":            stream,
		"cache_prompt":      true,
		"n_predict":         req.Options.NumPredict,
		"n_keep":            req.Options.NumKeep,
		"temperature":       req.Options.Temperature,
		"top_k":             req.Options.TopK,
		"top_p":             req.Options.TopP,
		"min_p":             req.Options.MinP,
		"stop":              req.Options.Stop,
		"repeat_penalty":    req.Options.RepeatPenalty,
		"repeat_last_n":     llamaServerRepeatLastN(req.Options.RepeatLastN, s.effectiveRequestNumCtx(req.Options.NumCtx)),
		"frequency_penalty": req.Options.FrequencyPenalty,
		"presence_penalty":  req.Options.PresencePenalty,
		"typical_p":         req.Options.TypicalP,
		"seed":              req.Options.Seed,
	}
	if len(req.Tools) > 0 {
		body["tools"] = req.Tools
	}
	if req.Logprobs {
		body["logprobs"] = true
		body["top_logprobs"] = max(req.TopLogprobs, 1)
	}
	if kwargs := llamaServerChatTemplateKwargs(req.Think); kwargs != nil {
		body["chat_template_kwargs"] = kwargs
	}
	if format, err := llamaServerChatResponseFormat(req.Format); err != nil {
		return nil, err
	} else if format != nil {
		body["response_format"] = format
	}

	return body, nil
}

func llamaServerChatTemplateKwargs(think *api.ThinkValue) map[string]any {
	if think == nil {
		return nil
	}

	kwargs := map[string]any{
		"enable_thinking": think.Bool(),
	}
	if think.IsString() {
		if effort := think.String(); effort != "" {
			kwargs["reasoning_effort"] = effort
		}
	}
	return kwargs
}

func llamaServerChatMessage(msg Message) (map[string]any, error) {
	converted := map[string]any{
		"role": msg.Role,
	}
	if msg.ToolCallID != "" {
		converted["tool_call_id"] = msg.ToolCallID
	}
	if msg.ToolName != "" {
		converted["name"] = msg.ToolName
	}
	if len(msg.ToolCalls) > 0 {
		toolCalls, err := llamaServerChatToolCalls(msg.ToolCalls)
		if err != nil {
			return nil, err
		}
		converted["tool_calls"] = toolCalls
	}

	if len(msg.Media) == 0 {
		converted["content"] = msg.Content
		return converted, nil
	}

	parts := make([]map[string]any, 0, len(msg.Media)+1)
	if msg.Content != "" {
		parts = append(parts, map[string]any{
			"type": "text",
			"text": msg.Content,
		})
	}
	for _, media := range msg.Media {
		part, err := llamaServerChatMediaPart(media)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	converted["content"] = parts
	return converted, nil
}

func llamaServerChatMediaPart(media MediaData) (map[string]any, error) {
	if format, ok := AudioFormat(media.Data); ok {
		return map[string]any{
			"type": "input_audio",
			"input_audio": map[string]any{
				"data":   base64.StdEncoding.EncodeToString(media.Data),
				"format": format,
			},
		}, nil
	}

	data, err := llamaServerMediaBytes(media.Data)
	if err != nil {
		return nil, err
	}
	mime := http.DetectContentType(data)
	if !strings.HasPrefix(mime, "image/") {
		mime = "image/jpeg"
	}
	return map[string]any{
		"type": "image_url",
		"image_url": map[string]any{
			"url": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data),
		},
	}, nil
}

func llamaServerMediaBytes(data []byte) ([]byte, error) {
	if http.DetectContentType(data) != "image/webp" {
		return data, nil
	}

	img, err := webp.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode WebP image: %w", err)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("encode WebP image as PNG: %w", err)
	}
	return buf.Bytes(), nil
}

func llamaServerChatToolCalls(tcs []api.ToolCall) ([]llamaServerChatToolCall, error) {
	toolCalls := make([]llamaServerChatToolCall, len(tcs))
	for i, tc := range tcs {
		toolCalls[i].ID = tc.ID
		toolCalls[i].Index = tc.Function.Index
		toolCalls[i].Type = "function"
		toolCalls[i].Function.Name = tc.Function.Name

		args, err := json.Marshal(tc.Function.Arguments)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal tool call arguments for %q: %w", tc.Function.Name, err)
		}
		toolCalls[i].Function.Arguments = string(args)
	}

	return toolCalls, nil
}

func llamaServerChatResponseFormat(format json.RawMessage) (map[string]any, error) {
	if len(format) == 0 {
		return nil, nil
	}

	switch string(format) {
	case `null`, `""`:
		return nil, nil
	case `"json"`:
		return map[string]any{"type": "json_object"}, nil
	default:
		if format[0] != '{' {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		var schema map[string]any
		if err := json.Unmarshal(format, &schema); err != nil {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		return map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "schema",
				"schema": schema,
			},
		}, nil
	}
}

func (s *llamaServerRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return nil, 0, err
	}
	defer s.sem.Release(1)

	var prompt any = input
	if len(media) > 0 {
		if len(s.launch.projectors) == 0 {
			return nil, 0, api.StatusError{StatusCode: http.StatusNotImplemented, ErrorMessage: "model does not support media embeddings"}
		}
		multimodal := llamaServerMultimodalPrompt{PromptString: input + strings.Repeat(s.llamaServerMediaMarker(), len(media))}
		for _, m := range media {
			data, err := llamaServerMediaBytes(m)
			if err != nil {
				return nil, 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
			}
			multimodal.MultimodalData = append(multimodal.MultimodalData, base64.StdEncoding.EncodeToString(data))
		}
		prompt = multimodal
	}

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return nil, 0, err
	} else if status != ServerStatusReady {
		return nil, 0, fmt.Errorf("unexpected server status: %s", status)
	}

	// Use "input" field (not "content") to get the OAI-compatible response format
	// which includes tokens_evaluated for prompt token counting
	req := map[string]any{"input": prompt}
	if s.rawEmbeddings {
		req["embd_normalize"] = -1
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, 0, fmt.Errorf("error marshaling embed data: %w", err)
	}

	// Use /v1/embeddings (OAI-compatible) to get tokens_evaluated in the response
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, 0, fmt.Errorf("error creating embed request: %w", err)
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, 0, fmt.Errorf("do embedding request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, 0, fmt.Errorf("error reading embed response: %w", err)
	}

	if resp.StatusCode >= 400 {
		statusCode, errMsg := normalizeEmbeddingError(resp.StatusCode, body)
		return nil, 0, api.StatusError{StatusCode: statusCode, ErrorMessage: errMsg}
	}

	// With "input" field, llama-server returns OAI-compatible format:
	//   {"data": [{"embedding": [0.1, ...], "tokens_evaluated": N}], "usage": {"prompt_tokens": N}}
	// With "content" field, it returns:
	//   [{"embedding": [[0.1, ...]], "index": 0}]
	var oaiResp struct {
		Data []struct {
			Embedding       json.RawMessage `json:"embedding"`
			TokensEvaluated int             `json:"tokens_evaluated"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &oaiResp); err == nil && len(oaiResp.Data) > 0 {
		var embedding []float32
		if err := json.Unmarshal(oaiResp.Data[0].Embedding, &embedding); err != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w", err)
		}
		promptTokens := oaiResp.Usage.PromptTokens
		if promptTokens == 0 {
			promptTokens = oaiResp.Data[0].TokensEvaluated
		}
		return embedding, promptTokens, nil
	}

	// Fallback: non-OAI array format [{"embedding": [[0.1, ...]], "index": 0}]
	var results []struct {
		Embedding json.RawMessage `json:"embedding"`
	}
	if err := json.Unmarshal(body, &results); err != nil {
		return nil, 0, fmt.Errorf("unmarshal embedding response: %w", err)
	}
	if len(results) == 0 {
		return nil, 0, fmt.Errorf("empty embedding response")
	}

	var embedding []float32
	if err := json.Unmarshal(results[0].Embedding, &embedding); err != nil {
		var nested [][]float32
		if err2 := json.Unmarshal(results[0].Embedding, &nested); err2 != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w (also tried nested: %w)", err, err2)
		}
		if len(nested) > 0 {
			embedding = nested[0]
		}
	}

	return embedding, 0, nil
}

func normalizeEmbeddingError(statusCode int, body []byte) (int, string) {
	raw := strings.TrimSpace(string(body))
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = raw
	}

	if isEmbeddingInputLimitError(errMsg) || isEmbeddingInputLimitError(raw) {
		// 413 (Request Entity Too Large) distinguishes "input too long" from
		// other 400s so the server's truncate-and-retry path can tell a real
		// length problem apart from unrelated validation.
		return http.StatusRequestEntityTooLarge, "the input length exceeds the context length"
	}

	return statusCode, errMsg
}

func extractLlamaServerErrorMessage(body []byte) string {
	var resp struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || len(resp.Error) == 0 {
		return ""
	}

	var msg string
	if err := json.Unmarshal(resp.Error, &msg); err == nil {
		return strings.TrimSpace(msg)
	}

	var nested struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(resp.Error, &nested); err == nil {
		return strings.TrimSpace(nested.Message)
	}

	return ""
}

const promptTooLongMessage = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"

func isEmbeddingInputLimitError(errMsg string) bool {
	msg := strings.ToLower(errMsg)
	return strings.Contains(msg, "too large") ||
		strings.Contains(msg, "context size") ||
		strings.Contains(msg, "context length") ||
		strings.Contains(msg, "physical batch size") ||
		strings.Contains(msg, "exceeds the available context")
}

func (s *llamaServerRunner) tokenize(ctx context.Context, content any, addSpecial bool) ([]int, error) {
	req := struct {
		Content    any  `json:"content"`
		AddSpecial bool `json:"add_special,omitempty"`
	}{
		Content:    content,
		AddSpecial: addSpecial,
	}

	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/tokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("tokenize error: %s", body)
	}

	var result struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, err
	}

	return result.Tokens, nil
}

// Tokenize calls llama-server's /tokenize endpoint.
func (s *llamaServerRunner) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenize(ctx, content, false)
}

// Detokenize calls llama-server's /detokenize endpoint.
func (s *llamaServerRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	data, err := json.Marshal(map[string][]int{"tokens": tokens})
	if err != nil {
		return "", err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/detokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return "", err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("detokenize error: %s", body)
	}

	var result struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return "", err
	}

	return result.Content, nil
}

func (s *llamaServerRunner) Close() error {
	return errors.Join(s.stopProcess(), s.removeSplitDirs())
}

func (s *llamaServerRunner) stopProcess() error {
	s.closeMu.Lock()
	defer s.closeMu.Unlock()
	if s.cmd != nil && s.cmd.Process != nil {
		if s.HasExited() {
			return nil
		}
		slog.Debug("stopping llama-server", "pid", s.Pid())
		if err := s.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return err
		}
		if s.done != nil {
			slog.Debug("waiting for llama-server to exit", "pid", s.Pid())
			<-s.done
		}
		slog.Debug("llama-server stopped", "pid", s.Pid())
	}
	return nil
}

// GetDeviceInfos returns device info for GPUs used by this runner, with FreeMemory
// updated to reflect actual usage. Uses the minimum of:
//   - Our accounting: TotalMemory minus tracked VRAM allocations
//   - System-reported: free VRAM from llama-server at load time minus our allocations
//
// The min-of-two approach handles both our own usage (accurate) and external
// consumers (system-reported, may be optimistic on some platforms).
func (s *llamaServerRunner) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if len(s.gpus) == 0 {
		return nil
	}
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	infos := make([]ml.DeviceInfo, len(s.gpus))
	for i, gpu := range s.gpus {
		infos[i] = gpu
		used := s.resolvedDeviceVRAMLocked(gpu, i)
		var perGPUUnmapped uint64
		if s.vmmUnmappedDelta > 0 {
			if s.memGPU > 0 && used > 0 {
				perGPUUnmapped = uint64((float64(s.vmmUnmappedDelta) * float64(used)) / float64(s.memGPU))
			} else {
				perGPUUnmapped = s.vmmUnmappedDelta / uint64(len(s.gpus))
			}
		}
		if perGPUUnmapped >= used {
			used = 0
		} else {
			used -= perGPUUnmapped
		}

		// Our accounting: total minus what we allocated
		var accountedFree uint64
		if used < gpu.TotalMemory {
			accountedFree = gpu.TotalMemory - used
		}

		// System-reported: what the GPU said was free at load time, minus what
		// we've allocated since. This captures external consumers on platforms
		// where the driver reports accurately.
		systemFree := accountedFree // default to our accounting
		if sysFree, ok := s.systemFreeAtLoad[gpu.Name]; ok {
			if used < sysFree {
				systemFree = sysFree - used
			} else {
				systemFree = 0
			}
		}

		// Take the minimum — never optimistic
		infos[i].FreeMemory = min(accountedFree, systemFree)
	}
	return infos
}

// MemorySize returns total and GPU memory usage parsed from llama-server's
// post-load log output. Full model-layer offload is reported as 100% GPU.
func (s *llamaServerRunner) MemorySize() (total, vram uint64) {
	s.memoryMu.RLock()
	memTotal := s.memTotal
	memGPU := s.memGPU
	memModelFileBacked := s.memModelFileBacked
	memCPUMappedModel := s.memCPUMappedModel
	totalLayers := s.totalLayers
	gpuLayers := s.gpuLayers
	gpuLayerOverflow := s.gpuLayerOverflow
	s.memoryMu.RUnlock()

	if memTotal > 0 {
		total, vram = memTotal, memGPU
		// With mmap, llama-server reports each CPU_Mapped model buffer as the
		// file-offset span of its CPU-resident tensors. During partial offload
		// that span covers nearly the whole file (the first and last tensors
		// stay on CPU), re-counting weights already held in device buffers.
		// Only buffers that mirror the on-disk file can overlap this way;
		// repacked copies such as CPU_REPACK are separate real allocations and
		// must be left intact. Weights cannot exceed the model file on disk, so
		// trim that overlap from the mmap-backed (reclaimable page cache) portion.
		if memCPUMappedModel > 0 {
			if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 && memModelFileBacked > modelSize {
				total -= min(memCPUMappedModel, memModelFileBacked-modelSize)
			}
		}
		if totalLayers > 0 && gpuLayers >= totalLayers && gpuLayerOverflow == 0 {
			total = vram
		}
		return total, vram
	}
	// Fallback: use model file size as a rough proxy
	slog.Debug("llama-server buffer sizes not available, falling back to file size estimate", "model", s.modelPath)
	if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 {
		total = modelSize
		vram = total
	}
	return total, vram
}

// PredictServerVRAM estimates VRAM usage for a model without spawning llama-server,
// honoring hybrid recurrent/attention architectures and the active KV cache quantization type.
func PredictServerVRAM(modelPath string, f *gguf.Model, numCtx int) uint64 {
	return PredictServerVRAMForParallel(modelPath, f, numCtx, 1)
}

func PredictServerVRAMWithFA(modelPath string, f *gguf.Model, numCtx int, flashAttn ml.FlashAttentionType) uint64 {
	return PredictServerVRAMForParallelWithFA(modelPath, f, numCtx, 1, flashAttn)
}

// cpuResidentInputWeightBytes returns the byte size of input embedding tensors that
// llama.cpp permanently pins to CPU RAM (llama-model.cpp: pimpl->dev_input = { cpu_dev, ... })
// and does not duplicate onto GPU dev_output (i.e., when a dedicated output.weight or cls.weight exists).
func cpuResidentInputWeightBytes(f *gguf.Model) uint64 {
	if f == nil {
		return 0
	}
	tensors := f.Tensors()
	hasDedicatedOutput := len(tensors.Items("output.weight")) > 0 || len(tensors.Items("cls.weight")) > 0
	if !hasDedicatedOutput {
		return 0
	}
	return tensors.Size("token_embd.weight", "per_layer_token_embd.weight")
}

// PredictServerVRAMForParallel estimates VRAM usage for a model with unified KV pool size numCtx
// and numParallel concurrent sequence slots (accounting for per-slot FP32 recurrent state buffers
// on hybrid/SSM/DeltaNet architectures while keeping pure-attention unified KV slot-invariant).
func PredictServerVRAMForParallel(modelPath string, f *gguf.Model, numCtx int, numParallel int) uint64 {
	return PredictServerVRAMForParallelWithFA(modelPath, f, numCtx, numParallel, ml.FlashAttentionEnabled)
}

func PredictServerVRAMForParallelWithFA(modelPath string, f *gguf.Model, numCtx int, numParallel int, flashAttn ml.FlashAttentionType) uint64 {
	weights := modelFileSize(modelPath, f)
	if f == nil {
		return weights
	}
	if cpuInput := cpuResidentInputWeightBytes(f); cpuInput > 0 && weights > cpuInput {
		weights -= cpuInput
	}
	var kvCache uint64
	if numCtx > 0 {
		kvCache = ComputeKVBytesPerToken(f, EffectiveKVCacheType(f, flashAttn)) * uint64(numCtx)
	}
	slots := uint64(max(numParallel, 1))
	recurrent := ComputeRecurrentBytesPerSlot(f) * slots
	return weights + kvCache + recurrent
}

// memoryParsingWriter wraps an io.Writer and parses llama-server log output
// for buffer size lines. It updates the runner's per-device VRAM tracking.
//
// Parsed line formats (all backends):
//
//	CUDA0 model buffer size =   852.89 MiB
//	CUDA0 KV buffer size =  1920.00 MiB
//	CUDA0 compute buffer size =   378.04 MiB
//	CPU_Mapped model buffer size =   308.23 MiB
//	CUDA_Host compute buffer size =   268.05 MiB
//	MTL0_Mapped model buffer size =  1918.35 MiB
//	ROCm0 model buffer size =  1918.35 MiB
//	llama_context:         CUDA0 layer input buffer size =     4.00 MiB (16 layers)
//	init_rotation:         CUDA0 rotation buffer size =    23.04 MiB
//	main: CUDA0 h_nextn buffer size =    32.00 MiB  (b12257: emitted as h_nextn_dev_alloc: MTL0 ... = 16.01 MiB)
type memoryParsingWriter struct {
	inner             io.Writer
	runner            *llamaServerRunner
	buffers           map[memoryBufferKey]memoryBuffer
	pendingLine       []byte
	inSpeculativeInit bool
}

type memoryBufferKey struct {
	component string
	backend   string
	kind      string
}

type memoryBuffer struct {
	bytes uint64
}

// deviceFreeRegex matches per-device free VRAM reported at model load time:
//
//	using device CUDA0 (NVIDIA GeForce RTX 4060 Ti) (0000:01:00.0) - 15221 MiB free
//	using device MTL0 (Apple M5 Max) (unknown id) - 110100 MiB free
//	using device ROCm0 (AMD Radeon RX 6800) (0000:06:00.0) - 16196 MiB free
var deviceFreeRegex = regexp.MustCompile(`using device (\S+)\s+\(.*\)\s+-\s+(\d+)\s+MiB free`)

// bufferSizeRegex matches llama-server buffer size lines and captures the
// component so repeated fit/probe values can be replaced by the final load.
var bufferSizeRegex = regexp.MustCompile(`(?m)(?:^|\n)[^\n:]*?([A-Za-z_][A-Za-z0-9_]*):\s+(\S+)\s+(layer input|rotation|h_nextn|model|KV|compute|output|RS)\s+buffer size\s*=\s*([\d.]+)\s*MiB`)

var (
	offloadedLayersRegex      = regexp.MustCompile(`offloaded\s+(\d+)/(\d+)\s+layers to GPU`)
	fitOverflowingLayersRegex = regexp.MustCompile(`common_params_fit_impl:\s+-\s+.+:\s+\d+\s+layers\s+\(\s*(\d+)\s+overflowing\)`)
	gpuOnlyFittedRegex        = regexp.MustCompile(`common_fit_gpu_only:\s+fitted\s+n_ctx\s*=\s*(\d+),\s*n_slots\s*=\s*(\d+)`)
)

func parseMetaBackendDevices(name string) ([]string, bool) {
	if !strings.HasPrefix(name, "Meta(") || !strings.HasSuffix(name, ")") {
		return nil, false
	}
	inner := strings.TrimSuffix(strings.TrimPrefix(name, "Meta("), ")")
	if inner == "" {
		return nil, false
	}
	parts := strings.Split(inner, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p != "" {
			out = append(out, p)
		}
	}
	return out, len(out) > 0
}

// isGPUBuffer returns true if the backend buffer name represents GPU memory.
// CPU, BLAS, and host-pinned buffers (*_Host, Meta(*_Host,...)) are not GPU memory.
// Device-mapped buffers (e.g., MTL0_Mapped) and Meta(ROCm0,ROCm1) TP buffers ARE GPU memory.
func isGPUBuffer(name string) bool {
	if members, ok := parseMetaBackendDevices(name); ok {
		for _, m := range members {
			if isGPUBuffer(m) {
				return true
			}
		}
		return false
	}
	if name == "CPU" || name == "BLAS" || strings.HasPrefix(name, "CPU_") {
		return false
	}
	if strings.HasSuffix(name, "_Host") {
		return false
	}
	return true
}

// deviceName returns the base device name for per-device VRAM tracking.
// Strips suffixes like _Mapped, _REPACK so that e.g. "MTL0_Mapped" is
// tracked under "MTL0" alongside "MTL0 KV buffer" and "MTL0 compute buffer".
func deviceName(backendName string) string {
	for _, suffix := range []string{"_Mapped", "_REPACK", "_Private"} {
		if strings.HasSuffix(backendName, suffix) {
			return strings.TrimSuffix(backendName, suffix)
		}
	}
	return backendName
}

func shouldSuppressLlamaServerNoiseLine(line []byte) bool {
	if envconfig.LogLevel() <= slog.LevelDebug {
		return false
	}
	trimmed := bytes.TrimSpace(line)
	if len(trimmed) == 0 {
		return true
	}
	// Never suppress any error/warning/OOM/cancel lines.
	lower := bytes.ToLower(trimmed)
	for _, keep := range [][]byte{
		[]byte("err"),
		[]byte("warn"),
		[]byte("wrn"),
		[]byte("fail"),
		[]byte("abort"),
		[]byte("assert"),
		[]byte("fault"),
		[]byte("cancel task"),
		[]byte("out of memory"),
	} {
		if bytes.Contains(lower, keep) {
			return false
		}
	}
	// Suppress repetitive per-request / per-3s slot progress & startup boilerplate at INFO level.
	for _, noisyPrefix := range [][]byte{
		[]byte("slot       select:"),
		[]byte("slot launch_slot_:"),
		[]byte("slot      release:"),
		[]byte("srv  init_listene:"),
		[]byte("srv  server_setup: security: no API key"),
		[]byte("cmn  common_param: common_params_print_info: verbosity ="),
		[]byte("srv          init: --cache-idle-slots requires --cache-ram"),
	} {
		if bytes.HasPrefix(trimmed, noisyPrefix) {
			return true
		}
	}
	if bytes.HasPrefix(trimmed, []byte("slot print_timing:")) {
		if bytes.Contains(trimmed, []byte("| prompt processing, n_tokens =")) ||
			bytes.Contains(trimmed, []byte("| n_gen =")) ||
			bytes.Contains(trimmed, []byte("|    graphs reused =")) ||
			bytes.Contains(trimmed, []byte("|       total time =")) {
			return true
		}
	}
	return false
}

func (w *memoryParsingWriter) Write(b []byte) (int, error) {
	if w.runner == nil {
		if w.inner == nil {
			return len(b), nil
		}
		return w.inner.Write(b)
	}
	if len(b) == 0 {
		return 0, nil
	}
	if w.runner.loadTracking.Load() {
		w.runner.noteLoadActivity(time.Now())
	}

	var forwardBuf bytes.Buffer
	label := strings.TrimSpace(w.runner.modelLabel())

	w.runner.memoryMu.Lock()
	w.pendingLine = append(w.pendingLine, b...)
	for {
		nl := bytes.IndexByte(w.pendingLine, '\n')
		if nl < 0 {
			break
		}
		line := bytes.TrimSuffix(w.pendingLine[:nl], []byte{'\r'})
		w.parseLogLineLocked(line)
		if !shouldSuppressLlamaServerNoiseLine(line) {
			if label != "" {
				forwardBuf.WriteString("[llama-server model=")
				forwardBuf.WriteString(label)
				forwardBuf.WriteString("] ")
			}
			forwardBuf.Write(line)
			forwardBuf.WriteByte('\n')
		}
		w.pendingLine = w.pendingLine[nl+1:]
	}
	if len(w.pendingLine) == 0 && cap(w.pendingLine) > 4096 {
		w.pendingLine = nil
	}
	w.runner.memoryMu.Unlock()

	if w.inner != nil && forwardBuf.Len() > 0 {
		if _, err := w.inner.Write(forwardBuf.Bytes()); err != nil {
			return 0, err
		}
	}
	return len(b), nil
}

func (w *memoryParsingWriter) Flush() {
	if w == nil || w.runner == nil {
		return
	}
	var forwardBuf bytes.Buffer
	label := strings.TrimSpace(w.runner.modelLabel())

	w.runner.memoryMu.Lock()
	if len(w.pendingLine) > 0 {
		line := bytes.TrimSuffix(w.pendingLine, []byte{'\r'})
		w.parseLogLineLocked(line)
		if !shouldSuppressLlamaServerNoiseLine(line) {
			if label != "" {
				forwardBuf.WriteString("[llama-server model=")
				forwardBuf.WriteString(label)
				forwardBuf.WriteString("] ")
			}
			forwardBuf.Write(line)
			forwardBuf.WriteByte('\n')
		}
		w.pendingLine = nil
	}
	w.runner.memoryMu.Unlock()

	if w.inner != nil && forwardBuf.Len() > 0 {
		_, _ = w.inner.Write(forwardBuf.Bytes())
	}
}

func (w *memoryParsingWriter) parseLogLineLocked(line []byte) {
	if bytes.Contains(line, []byte("common_speculative_init_result: loading draft model")) ||
		bytes.Contains(line, []byte("common_speculative_init_result: creating MTP draft context")) ||
		bytes.Contains(line, []byte("adding speculative implementation")) {
		w.inSpeculativeInit = true
	} else if bytes.Contains(line, []byte("mtmd_model:")) ||
		bytes.Contains(line, []byte("alloc_compute_meta:")) ||
		bytes.Contains(line, []byte("loaded multimodal model")) ||
		bytes.Contains(line, []byte("initializing, n_slots =")) ||
		bytes.Contains(line, []byte("speculative decoding context initialized")) ||
		bytes.Contains(line, []byte("failed to create MTP context")) ||
		bytes.Contains(line, []byte("failed to load draft model")) {
		w.inSpeculativeInit = false
	} else if !w.inSpeculativeInit && bytes.Contains(line, []byte("llama_model_loader: loaded meta data")) {
		for k := range w.buffers {
			if strings.HasPrefix(k.component, "spec_") {
				delete(w.buffers, k)
			}
		}
	}

	if match := deviceFreeRegex.FindSubmatch(line); match != nil {
		devName := string(match[1])
		if mib, err := strconv.ParseUint(string(match[2]), 10, 64); err == nil {
			w.runner.systemFreeAtLoad[devName] = mib * 1024 * 1024
		}
	}
	if w.runner.authoritativeVRAMSynced {
		return
	}
	for _, match := range offloadedLayersRegex.FindAllSubmatch(line, -1) {
		loaded, loadedErr := strconv.ParseUint(string(match[1]), 10, 64)
		total, totalErr := strconv.ParseUint(string(match[2]), 10, 64)
		if loadedErr == nil && totalErr == nil {
			w.runner.gpuLayers = loaded
			w.runner.totalLayers = total
		}
	}
	for _, match := range fitOverflowingLayersRegex.FindAllSubmatch(line, -1) {
		overflowing, err := strconv.ParseUint(string(match[1]), 10, 64)
		if err == nil && overflowing > 0 {
			w.runner.gpuLayerOverflow += int(overflowing)
		}
	}
	if match := gpuOnlyFittedRegex.FindSubmatch(line); match != nil {
		if fittedCtx, err := strconv.Atoi(string(match[1])); err == nil && fittedCtx > 0 {
			w.runner.fittedNumCtx = fittedCtx
		}
		if fittedSlots, err := strconv.Atoi(string(match[2])); err == nil && fittedSlots > 0 {
			w.runner.fittedNumParallel = fittedSlots
		}
	}
	for _, match := range bufferSizeRegex.FindAllSubmatch(line, -1) {
		component := string(match[1])
		if w.inSpeculativeInit {
			component = "spec_" + component
		}
		backendName := string(match[2])
		if mib, err := strconv.ParseFloat(string(match[4]), 64); err == nil {
			if w.buffers == nil {
				w.buffers = make(map[memoryBufferKey]memoryBuffer)
			}
			w.buffers[memoryBufferKey{
				component: component,
				backend:   backendName,
				kind:      string(match[3]),
			}] = memoryBuffer{bytes: uint64(mib * 1024 * 1024)}
			w.updateRunnerMemoryLocked()
		}
	}
}

func (w *memoryParsingWriter) updateRunnerMemoryLocked() {
	var total, gpu, modelFileBacked, cpuMappedModel uint64
	byDevice := make(map[string]uint64)

	for key, buffer := range w.buffers {
		total += buffer.bytes
		if key.kind == "model" {
			onGPU := isGPUBuffer(key.backend)
			mmapBacked := strings.HasSuffix(key.backend, "_Mapped")
			// Device copies and mmap views mirror the on-disk weights, so their
			// spans can overlap and double-count on partial offload. Repacked or
			// host-pinned CPU copies (e.g. CPU_REPACK) are separate real
			// allocations that never overlap the file, so keep them out of the base.
			if onGPU || mmapBacked {
				modelFileBacked += buffer.bytes
			}
			if !onGPU && mmapBacked {
				cpuMappedModel += buffer.bytes
			}
		}
		if isGPUBuffer(key.backend) {
			gpu += buffer.bytes
			if members, ok := parseMetaBackendDevices(key.backend); ok {
				var gpuMembers []string
				for _, m := range members {
					if isGPUBuffer(m) {
						gpuMembers = append(gpuMembers, deviceName(m))
					}
				}
				if len(gpuMembers) > 0 {
					share := buffer.bytes / uint64(len(gpuMembers))
					rem := buffer.bytes % uint64(len(gpuMembers))
					for i, dev := range gpuMembers {
						add := share
						if i == 0 {
							add += rem
						}
						byDevice[dev] += add
					}
				}
			} else {
				byDevice[deviceName(key.backend)] += buffer.bytes
			}
		}
	}

	w.runner.memTotal = total
	w.runner.memGPU = gpu
	w.runner.memModelFileBacked = modelFileBacked
	w.runner.memCPUMappedModel = cpuMappedModel
	w.runner.vramByDevice = byDevice
}

func childBackendDeviceName(gpu ml.DeviceInfo, ordinal int) string {
	switch {
	case strings.EqualFold(gpu.Library, "ROCm"):
		return fmt.Sprintf("ROCm%d", ordinal)
	case strings.EqualFold(gpu.Library, "CUDA"):
		return fmt.Sprintf("CUDA%d", ordinal)
	case strings.EqualFold(gpu.Library, "Vulkan"):
		return fmt.Sprintf("Vulkan%d", ordinal)
	case strings.EqualFold(gpu.Library, "Metal"):
		return fmt.Sprintf("MTL%d", ordinal)
	case strings.EqualFold(gpu.Library, "SYCL"):
		return fmt.Sprintf("SYCL%d", ordinal)
	case strings.EqualFold(gpu.Library, "MUSA"):
		return fmt.Sprintf("MUSA%d", ordinal)
	case strings.EqualFold(gpu.Library, "CANN"):
		return fmt.Sprintf("CANN%d", ordinal)
	default:
		return ""
	}
}

func (s *llamaServerRunner) resolvedDeviceVRAMLocked(gpu ml.DeviceInfo, idx int) uint64 {
	if used := s.vramByDevice[gpu.Name]; used > 0 {
		return used
	}
	if childName := childBackendDeviceName(gpu, idx); childName != "" {
		if used := s.vramByDevice[childName]; used > 0 {
			return used
		}
	}
	if len(s.gpus) == 1 && s.memGPU > 0 {
		return s.memGPU
	}
	return 0
}

// VRAMByGPU returns the VRAM used by this runner on the specified device.
// The values are parsed from llama-server's buffer size log output during model load
// (model tensors + KV cache + compute buffers).
func (s *llamaServerRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	// Map DeviceID to the log device name used by llama-server.
	// Discovery stores the device name (e.g., "CUDA0", "ROCm0", "MTL0") from
	// --list-devices stdout, which matches the buffer log prefix.
	for i, gpu := range s.gpus {
		if gpu.DeviceID == id {
			return s.resolvedDeviceVRAMLocked(gpu, i)
		}
	}
	return 0
}
