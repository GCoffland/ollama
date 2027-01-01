package llm

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

var ErrLoadRequiredFull = errors.New("unable to load full model on GPU")

type filteredEnv []string

func (e filteredEnv) LogValue() slog.Value {
	var attrs []slog.Attr
	for _, env := range e {
		if key, value, ok := strings.Cut(env, "="); ok {
			if filteredEnvLogKey(key) {
				attrs = append(attrs, slog.String(key, filteredEnvLogValue(key, value)))
			}
		}
	}
	return slog.GroupValue(attrs...)
}

func filteredEnvLogKey(key string) bool {
	return strings.HasPrefix(key, "CUDA_") ||
		strings.HasPrefix(key, "ROCR_") ||
		strings.HasPrefix(key, "ROCM_") ||
		strings.HasPrefix(key, "HIP_") ||
		strings.HasPrefix(key, "HSA_") ||
		strings.HasPrefix(key, "GGML_") ||
		slices.Contains([]string{
			"PATH",
			"LD_LIBRARY_PATH",
			"DYLD_LIBRARY_PATH",
		}, key)
}

func filteredEnvLogValue(key, value string) string {
	for _, token := range []string{"API", "KEY", "TOKEN", "SECRET", "PASSWORD", "PASS", "CREDENTIAL", "AUTH"} {
		if strings.Contains(strings.ToUpper(key), token) {
			return "[redacted]"
		}
	}
	return value
}

type LlamaServer interface {
	ModelPath() string
	Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error)
	Ping(ctx context.Context) error
	WaitUntilRunning(ctx context.Context) error
	Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error
	Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error
	ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error)
	Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error)
	Tokenize(ctx context.Context, content string) ([]int, error)
	Detokenize(ctx context.Context, tokens []int) (string, error)
	Close() error
	MemorySize() (total, vram uint64)
	VRAMByGPU(id ml.DeviceID) uint64
	Pid() int
	GetPort() int
	GetDeviceInfos(ctx context.Context) []ml.DeviceInfo
	HasExited() bool
	ContextLength() int
}

const DefaultGPUOnlyFitTargetMiB = 256

type LlamaServerConfig struct {
	DisableJinja         bool
	ContextShift         bool
	EnableMTP            bool
	GPUOnly              bool
	FitMinCtx            int
	FitMinSlots          int
	SplitMode            string
	TensorSplit          string
	DisplayName          string
	ReplicaID            int
	KVVRAMBudget         string
	KVPoolTokens         int
	HostKVCacheBytes     uint64
	HostKVCacheSet       bool
	HostKVCacheDir       string
	ManifestDigest       string
	DraftModelPath       string
	DraftModelShardPaths []string
}

// KVPagedStats reports real-time block-paged KV pool & RadixAttention prefix-tree
// telemetry returned by llama-server's /props endpoint.
type KVPagedStats struct {
	Paged                bool   `json:"paged"`
	PageSize             int    `json:"page_size"`
	TotalPages           int    `json:"total_pages"`
	FreePages            int    `json:"free_pages"`
	UsedPages            int    `json:"used_pages"`
	PinnedPages          int    `json:"pinned_pages"`
	EvictableRadixPages  int    `json:"evictable_radix_pages"`
	RadixCachedPages     int    `json:"radix_cached_pages"`
	RadixHitTokens       uint64 `json:"radix_hit_tokens"`
	RecurrentCheckpoints int    `json:"recurrent_checkpoints"`
	L2Enabled            bool   `json:"l2_enabled"`
	L2HitTokens          uint64 `json:"l2_hit_tokens"`
	L2WriteBlocks        uint64 `json:"l2_write_blocks"`
	L2CachedBytes        uint64 `json:"l2_cached_bytes"`
	TotalTokens          int    `json:"total_tokens"`
	FreeTokens           int    `json:"free_tokens"`
	UsedTokens           int    `json:"used_tokens"`
}

// KVPagedStatsProvider is an optional interface implemented by runners that expose
// live block-paged KV & RadixTree telemetry.
type KVPagedStatsProvider interface {
	FetchKVPagedStats(ctx context.Context) (KVPagedStats, bool)
}

type VRAMDeviceBreakdown struct {
	ModelBytes   uint64 `json:"model_bytes"`
	ContextBytes uint64 `json:"context_bytes"`
	ComputeBytes uint64 `json:"compute_bytes"`
	TotalBytes   uint64 `json:"total_bytes"`
}

// VRAMStatus reports live VMM physical vs. virtual memory residency and auxiliary
// state for a loaded llama-server runner.
type VRAMStatus struct {
	VMMSupported         bool                           `json:"vmm_supported"`
	KVVMM                bool                           `json:"kv_vmm_active"`
	KVVirtualBytes       uint64                         `json:"kv_virtual_bytes"`
	KVMappedBytes        uint64                         `json:"kv_mapped_bytes"`
	KVPinnedBytes        uint64                         `json:"kv_pinned_bytes"`
	KVReclaimableBytes   uint64                         `json:"kv_reclaimable_bytes"`
	RSVirtualBytes       uint64                         `json:"rs_virtual_bytes"`
	RSMappedBytes        uint64                         `json:"rs_mapped_bytes"`
	RSReclaimableBytes   uint64                         `json:"rs_reclaimable_bytes"`
	MMProjConfigured     bool                           `json:"mmproj_configured"`
	MMProjLazy           bool                           `json:"mmproj_lazy"`
	MMProjResident       bool                           `json:"mmproj_resident"`
	MMProjEstimatedBytes uint64                         `json:"mmproj_estimated_bytes"`
	MMProjInflight       int                            `json:"mmproj_inflight"`
	WeightsVMM           bool                           `json:"weights_vmm_active"`
	WeightsVirtualBytes  uint64                         `json:"weights_virtual_bytes"`
	WeightsMappedBytes   uint64                         `json:"weights_mapped_bytes"`
	WeightsParkedBytes   uint64                         `json:"weights_parked_bytes"`
	ActiveSlots          int                            `json:"active_slots"`
	NCtx                 int                            `json:"n_ctx,omitempty"`
	NSlots               int                            `json:"n_slots,omitempty"`
	TotalLayers          int                            `json:"total_layers,omitempty"`
	GPULayers            int                            `json:"gpu_layers,omitempty"`
	HostBytes            uint64                         `json:"host_bytes,omitempty"`
	HostModelBytes       uint64                         `json:"host_model_bytes,omitempty"`
	HostMappedModelBytes uint64                         `json:"host_mapped_model_bytes,omitempty"`
	Devices              map[string]VRAMDeviceBreakdown `json:"devices,omitempty"`
}

type VRAMTrimRequest struct {
	KV     bool `json:"kv"`
	MMProj bool `json:"mmproj"`
	RS     bool `json:"rs"`
}

type VRAMTrimResponse struct {
	FreedBytes       uint64     `json:"freed_bytes"`
	FreedKVBytes     uint64     `json:"freed_kv_bytes"`
	FreedMMProjBytes uint64     `json:"freed_mmproj_bytes"`
	FreedRSBytes     uint64     `json:"freed_rs_bytes"`
	Status           VRAMStatus `json:"status"`
}

type VRAMParkResponse struct {
	FreedBytes         uint64     `json:"freed_bytes"`
	WeightsParkedBytes uint64     `json:"weights_parked_bytes"`
	Status             VRAMStatus `json:"status"`
}

type VRAMUnparkResponse struct {
	RestoredBytes uint64     `json:"restored_bytes"`
	ElapsedMS     float64    `json:"elapsed_ms"`
	Status        VRAMStatus `json:"status"`
}

// VRAMVirtualizer is an optional interface implemented by runners supporting
// demand-paged VMM KV/RS buffers, lazy mmproj, and partial tail-weight parking.
type VRAMVirtualizer interface {
	FetchVRAMStatus(ctx context.Context) (VRAMStatus, bool)
	TrimVRAM(ctx context.Context, req VRAMTrimRequest) (VRAMTrimResponse, error)
	ParkWeights(ctx context.Context, bytes uint64) (VRAMParkResponse, error)
	UnparkWeights(ctx context.Context) (VRAMUnparkResponse, error)
}

// IsLlamaCPP reports whether the server is backed by the llama.cpp
// llama-server runner implementation.
func IsLlamaCPP(s LlamaServer) bool {
	_, ok := s.(*llamaServerRunner)
	return ok
}

// LoadModel loads GGUF model metadata from disk.
//
// It collects array values for arrays with a size less than or equal to
// maxArraySize. If maxArraySize is 0, the default value of 1024 is used. If
// the maxArraySize is negative, all arrays are collected.
func LoadModel(model string, maxArraySize int, shards ...string) (*gguf.Model, error) {
	return gguf.ReadModel(model, maxArraySize, shards...)
}

// NewLlamaServer creates a new llama-server runner for the given model.
// All GGUF models are served via the upstream llama-server subprocess.
func NewLlamaServer(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters, projectors []string, opts api.Options, numParallel int, config LlamaServerConfig) (LlamaServer, error) {
	slog.Info("using llama-server for model", "model", modelPath)

	// Verify the requested context size is <= the model training size
	trainCtx := f.KV().ContextLength()
	if opts.NumCtx > int(trainCtx) && trainCtx > 0 {
		slog.Warn("requested context size too large for model", "num_ctx", opts.NumCtx, "n_ctx_train", trainCtx)
		opts.NumCtx = int(trainCtx)
	}

	kvct := EffectiveKVCacheType(f, LlamaServerFlashAttention(gpus))
	return NewLlamaServerRunner(gpus, modelPath, f, adapters, projectors, opts, numParallel, kvct, config)
}

// Server status types

type ServerStatus int

const (
	ServerStatusReady ServerStatus = iota
	ServerStatusNoSlotsAvailable
	ServerStatusLaunched
	ServerStatusLoadingModel
	ServerStatusNotResponding
	ServerStatusError
)

func (s ServerStatus) String() string {
	switch s {
	case ServerStatusReady:
		return "llm server ready"
	case ServerStatusNoSlotsAvailable:
		return "llm busy - no slots available"
	case ServerStatusLaunched:
		return "llm server launched"
	case ServerStatusLoadingModel:
		return "llm server loading model"
	case ServerStatusNotResponding:
		return "llm server not responding"
	default:
		return "llm server error"
	}
}

type ServerStatusResponse struct {
	Status   ServerStatus `json:"status"`
	Progress float32      `json:"progress"`
}

// Request/Response types

const (
	llamaServerStreamInitialBufferSize = 64 * 1024
	// llamaServerStreamMaxBufferSize bounds a single runner response stream line.
	llamaServerStreamMaxBufferSize = 8 * format.MegaByte
)

type MediaKind string

const (
	MediaKindUnknown MediaKind = ""
	MediaKindImage   MediaKind = "image"
	MediaKindAudio   MediaKind = "audio"
)

type MediaData struct {
	Data []byte `json:"data"`
	ID   int    `json:"id"`
	Kind MediaKind
	// TagOffsets are the byte offsets of this attachment's tags, in prompt order.
	TagOffsets []int `json:"tag_offsets,omitempty"`
}

type Message struct {
	Role       string
	Content    string
	Thinking   string
	Media      []MediaData
	ToolCalls  []api.ToolCall
	ToolName   string
	ToolCallID string
}

func MessageFromAPI(msg api.Message) Message {
	media := make([]MediaData, len(msg.Images))
	for i, data := range msg.Images {
		media[i] = NewMediaData(i, data)
	}

	return Message{
		Role:       msg.Role,
		Content:    msg.Content,
		Thinking:   msg.Thinking,
		Media:      media,
		ToolCalls:  msg.ToolCalls,
		ToolName:   msg.ToolName,
		ToolCallID: msg.ToolCallID,
	}
}

type CompletionRequest struct {
	Prompt  string
	Format  json.RawMessage
	Media   []MediaData
	Options *api.Options
	// JSONDocument selects model-decoded content instead of a JSON sampling grammar.
	JSONDocument bool

	Shift           bool
	Truncate        bool
	PreservedTokens []string // parser tokens to render as text; ignored by non-llama-server runners
	ToolCallTag     string   // raw generic tool parser tag, if any
	LeadingBOS      string   // textual BOS emitted by Go rendering, if any
	// ThinkingClose holds the strings any of which ends the thinking the
	// response begins with, which Format leaves free; none when the response
	// starts in content.
	ThinkingClose []string
	FormatFrames  *model.StructuredOutputFrames // MLX framed structured output, when the parser supplies it

	// Logprobs specifies whether to include log probabilities in the response
	Logprobs bool

	// TopLogprobs specifies the number of most likely alternative tokens to return (0-20)
	TopLogprobs int
}

type ChatRequest struct {
	Messages []api.Message
	Tools    api.Tools
	Format   json.RawMessage
	Options  *api.Options
	Think    *api.ThinkValue
	Shift    bool

	Logprobs    bool
	TopLogprobs int
}

type ChatResponse struct {
	Message               api.Message   `json:"message"`
	DoneReason            DoneReason    `json:"done_reason"`
	Done                  bool          `json:"done"`
	PromptEvalCount       int           `json:"prompt_eval_count"`
	PromptEvalCachedCount *int          `json:"prompt_eval_cached_count,omitempty"`
	PromptEvalDuration    time.Duration `json:"prompt_eval_duration"`
	EvalCount             int           `json:"eval_count"`
	EvalDuration          time.Duration `json:"eval_duration"`
	Logprobs              []Logprob     `json:"logprobs,omitempty"`
}

// DoneReason represents the reason why a completion response is done
type DoneReason int

const (
	DoneReasonStop DoneReason = iota
	DoneReasonLength
	DoneReasonConnectionClosed
)

func (d DoneReason) String() string {
	switch d {
	case DoneReasonLength:
		return "length"
	case DoneReasonStop:
		return "stop"
	default:
		return ""
	}
}

// TokenLogprob represents log probability information for a single token alternative.
type TokenLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
}

// Logprob contains log probability information for a generated token.
type Logprob struct {
	TokenLogprob
	TopLogprobs []TokenLogprob `json:"top_logprobs,omitempty"`
}

type CompletionResponse struct {
	Content               string        `json:"content"`
	DoneReason            DoneReason    `json:"done_reason"`
	Done                  bool          `json:"done"`
	PromptEvalCount       int           `json:"prompt_eval_count"`
	PromptEvalCachedCount *int          `json:"prompt_eval_cached_count,omitempty"`
	PromptEvalDuration    time.Duration `json:"prompt_eval_duration"`
	EvalCount             int           `json:"eval_count"`
	EvalDuration          time.Duration `json:"eval_duration"`

	// Logprobs contains log probability information if requested
	Logprobs []Logprob `json:"logprobs,omitempty"`
}
