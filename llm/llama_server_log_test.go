package llm

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLlamaServerLogTaggingAndNoiseFiltering(t *testing.T) {
	t.Setenv("OLLAMA_DEBUG", "INFO")

	var out bytes.Buffer
	runner := &llamaServerRunner{
		displayName:      "qwen3.8:27b-mtp-q8_0",
		replicaID:        1,
		systemFreeAtLoad: make(map[string]uint64),
	}
	w := &memoryParsingWriter{
		inner:   &out,
		runner:  runner,
		buffers: make(map[memoryBufferKey]memoryBuffer),
	}

	rawLog := "" +
		"srv  init_listene: The UI is disabled\n" +
		"cmn  common_param: common_params_print_info: verbosity = 3\n" +
		"common_fit_gpu_only: fitted n_ctx = 65536, n_slots = 4 (GPU used = 30987.44 MiB, free = 31286.00 MiB, margin = 256.00 MiB)\n" +
		"slot       select: id  0 | task -1 | selected slot by LRU, n_tokens = 0, t_last = -1\n" +
		"slot launch_slot_: id  0 | task 0 | processing task, is_child = 0\n" +
		"slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   1024, progress = 0.23, t =   3.62 s / 282.68 tokens per second\n" +
		"slot print_timing: id  0 | task 0 | n_gen =    103, tg =   4.43 t/s, tg_3s =   4.47 t/s\n" +
		"slot print_timing: id  0 | task 0 | prompt eval time =    2908.93 ms /  2244 tokens (    1.30 ms per token,   771.42 tokens per second)\n" +
		"slot print_timing: id  0 | task 0 |        eval time =   10817.40 ms /   549 tokens (   19.74 ms per token,    50.66 tokens per second)\n" +
		"slot print_timing: id  0 | task 0 | draft acceptance = 0.65132 (  396 accepted /   608 generated), mean len =  3.61\n" +
		"slot      release: id  0 | task 0 | stop processing: n_tokens = 5864, truncated = 0\n" +
		"srv          stop: cancel task, id_task = 900\n"

	_, err := w.Write([]byte(rawLog))
	require.NoError(t, err)

	require.Equal(t, 65536, runner.fittedNumCtx, "memoryParsingWriter must still parse fitted n_ctx even while filtering noisy stdout")
	require.Equal(t, 4, runner.fittedNumParallel, "memoryParsingWriter must still parse fitted n_slots")

	got := out.String()
	require.Contains(t, got, "[llama-server model=qwen3.8:27b-mtp-q8_0] common_fit_gpu_only: fitted n_ctx = 65536")
	require.Contains(t, got, "[llama-server model=qwen3.8:27b-mtp-q8_0] slot print_timing: id  0 | task 0 | prompt eval time =")
	require.Contains(t, got, "[llama-server model=qwen3.8:27b-mtp-q8_0] slot print_timing: id  0 | task 0 | draft acceptance =")
	require.Contains(t, got, "[llama-server model=qwen3.8:27b-mtp-q8_0] srv          stop: cancel task, id_task = 900")

	require.NotContains(t, got, "The UI is disabled")
	require.NotContains(t, got, "selected slot by LRU")
	require.NotContains(t, got, "launch_slot_")
	require.NotContains(t, got, "prompt processing, n_tokens =")
	require.NotContains(t, got, "n_gen =    103")
	require.NotContains(t, got, "stop processing:")

	// Unterminated final crash line must flush cleanly on subprocess exit.
	_, err = w.Write([]byte("GGML_ASSERT(x > 0) failed without trailing newline"))
	require.NoError(t, err)
	w.Flush()
	require.Contains(t, out.String(), "[llama-server model=qwen3.8:27b-mtp-q8_0] GGML_ASSERT(x > 0) failed without trailing newline\n")
}
