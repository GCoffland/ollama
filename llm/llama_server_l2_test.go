package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"testing"

	"github.com/ollama/ollama/format"
)

func TestParseHostKVCacheBytes(t *testing.T) {
	cases := []struct {
		in      string
		want    uint64
		wantErr bool
	}{
		{in: "", want: 0},
		{in: "0", want: 0},
		{in: "0.0", want: 0},
		{in: "0.5", want: format.GibiByte / 2},
		{in: "2", want: 2 * format.GibiByte},
		{in: "16GiB", want: 16 * format.GibiByte},
		{in: "4 GB", want: 4 * format.GibiByte},
		{in: "-1", wantErr: true},
		{in: "NaN", wantErr: true},
		{in: "invalid", wantErr: true},
	}

	for _, tc := range cases {
		got, err := ParseHostKVCacheBytes(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Fatalf("ParseHostKVCacheBytes(%q) unexpectedly succeeded with %d", tc.in, got)
			}
			continue
		}
		if err != nil {
			t.Fatalf("ParseHostKVCacheBytes(%q) returned error: %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("ParseHostKVCacheBytes(%q) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestHostKVCacheExtraEnvsForStart(t *testing.T) {
	launch := llamaServerLaunchConfig{
		extraEnvs: map[string]string{
			"LLAMA_MEDIA_MARKER": "marker123",
		},
		config: LlamaServerConfig{
			HostKVCacheBytes: 8 * format.GibiByte,
			HostKVCacheSet:   true,
			HostKVCacheDir:   "/dev/shm/ollama-l2-test",
			ManifestDigest:   "sha256-deadbeef1234",
		},
	}

	envs := launch.extraEnvsForStart()
	if envs["OLLAMA_HOST_KV_CACHE_BYTES"] != strconv.FormatUint(8*format.GibiByte, 10) {
		t.Fatalf("OLLAMA_HOST_KV_CACHE_BYTES = %q, want %d", envs["OLLAMA_HOST_KV_CACHE_BYTES"], uint64(8*format.GibiByte))
	}
	if envs["OLLAMA_HOST_KV_CACHE_DIR"] != "/dev/shm/ollama-l2-test" {
		t.Fatalf("OLLAMA_HOST_KV_CACHE_DIR = %q, want /dev/shm/ollama-l2-test", envs["OLLAMA_HOST_KV_CACHE_DIR"])
	}
	if envs["OLLAMA_MODEL_DIGEST"] != "sha256-deadbeef1234" {
		t.Fatalf("OLLAMA_MODEL_DIGEST = %q, want sha256-deadbeef1234", envs["OLLAMA_MODEL_DIGEST"])
	}

	// Explicit hot-reload disable (HostKVCacheSet=true, HostKVCacheBytes=0) must pass "0"
	// so inherited parent env OLLAMA_HOST_KV_CACHE_GB does not stay active.
	disabled := llamaServerLaunchConfig{
		config: LlamaServerConfig{
			HostKVCacheBytes: 0,
			HostKVCacheSet:   true,
		},
	}
	disabledEnvs := disabled.extraEnvsForStart()
	if disabledEnvs["OLLAMA_HOST_KV_CACHE_BYTES"] != "0" {
		t.Fatalf("expected explicit OLLAMA_HOST_KV_CACHE_BYTES=0 when disabled, got %q", disabledEnvs["OLLAMA_HOST_KV_CACHE_BYTES"])
	}
}

func TestFetchKVPagedStatsIncludesL2Telemetry(t *testing.T) {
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
				"total_pages": 128,
				"free_pages": 64,
				"used_pages": 64,
				"pinned_pages": 16,
				"evictable_radix_pages": 48,
				"radix_cached_pages": 64,
				"radix_hit_tokens": 1024,
				"recurrent_checkpoints": 4,
				"l2_enabled": true,
				"l2_hit_tokens": 768,
				"l2_write_blocks": 48,
				"l2_cached_bytes": 16777216,
				"total_tokens": 2048,
				"free_tokens": 1792,
				"used_tokens": 256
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
	if !ok || !st.Paged || !st.L2Enabled {
		t.Fatalf("expected paged+L2 enabled telemetry, got ok=%v stats=%+v", ok, st)
	}
	if st.L2HitTokens != 768 || st.L2WriteBlocks != 48 || st.L2CachedBytes != 16777216 {
		t.Fatalf("unexpected L2 telemetry: %+v", st)
	}
}
