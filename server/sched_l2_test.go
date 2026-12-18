package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// TestSchedHostKVCacheEvictionReloadHotReloadAndCleanup verifies Phase 5 scheduler behavior:
// 1. OLLAMA_HOST_KV_CACHE_GB configures a shared Host-RAM L2 store directory and byte budget across runners.
// 2. When Model A is fully evicted to load Model B and later reloaded, the reloaded runner receives the
//    exact same shared HostKVCacheDir, HostKVCacheBytes, and ManifestDigest so Host-RAM L2 DMA restore hits.
// 3. /api/ps exposes live L2HitTokens & L2CachedBytes telemetry, /api/admin/config hot-reloads host_kv_cache_gb,
//    and cancelling the scheduler context cleans up the owned Host-RAM L2 store directory.
func TestSchedHostKVCacheEvictionReloadHotReloadAndCleanup(t *testing.T) {
	t.Setenv("OLLAMA_GPU_ONLY", "true")
	t.Setenv("OLLAMA_HOST_KV_CACHE_GB", "2.5")
	t.Setenv("OLLAMA_HOST_KV_CACHE_DIR", "")
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond

	l2Dir := s.HostKVCacheDir()
	require.NotEmpty(t, l2Dir)
	require.NoError(t, os.MkdirAll(l2Dir, 0o700))
	dummyBlock := filepath.Join(l2Dir, "blk_test.l2kv")
	require.NoError(t, os.WriteFile(dummyBlock, []byte("l2-data"), 0o600))

	// 1 GPU with 32 GiB VRAM so loading a 24 GiB Model B forces full eviction of 24 GiB Model A.
	gpus := mockMultiGPUs(1, 32*format.GibiByte)
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return gpus
	}
	s.getSystemInfoFn = func() ml.SystemInfo {
		return ml.SystemInfo{TotalMemory: 128 * format.GibiByte, FreeMemory: 128 * format.GibiByte}
	}

	var mu sync.Mutex
	type launchRecord struct {
		modelPath string
		cfg       llm.LlamaServerConfig
		srv       *mockPagedLlamaServer
	}
	var launches []launchRecord

	s.newServerFn = func(_ ml.SystemInfo, assigned []ml.DeviceInfo, modelPath string, _ *gguf.Model, _ []string, _ []string, opts api.Options, _ int, cfg llm.LlamaServerConfig) (llm.LlamaServer, error) {
		perGPU := uint64(24 * format.GibiByte)
		vramMap := make(map[ml.DeviceID]uint64, len(assigned))
		for _, g := range assigned {
			vramMap[g.DeviceID] = perGPU
		}
		srv := &mockPagedLlamaServer{
			mockLlm: &mockLlm{
				modelPath:     modelPath,
				vramSize:      perGPU,
				totalSize:     perGPU,
				vramByGPU:     vramMap,
				contextLength: opts.NumCtx,
			},
			stats: llm.KVPagedStats{
				Paged:          true,
				PageSize:       16,
				TotalPages:     256,
				FreePages:      192,
				UsedPages:      64,
				PinnedPages:    0,
				RadixHitTokens: 1024,
				L2Enabled:      cfg.HostKVCacheBytes > 0,
				L2HitTokens:    896,
				L2WriteBlocks:  56,
				L2CachedBytes:  33554432,
				TotalTokens:    4096,
				FreeTokens:     4096,
				UsedTokens:     0,
			},
		}
		mu.Lock()
		launches = append(launches, launchRecord{modelPath: modelPath, cfg: cfg, srv: srv})
		mu.Unlock()
		return srv, nil
	}

	s.Run(ctx)

	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	keepAlive := &api.Duration{Duration: 5 * time.Minute}

	modelA := createReplicaTestModel(t, "model-a-l2:latest", 24, 32768)
	modelA.Digest = "sha256-model-a-digest-001"
	modelB := createReplicaTestModel(t, "model-b-evictor:latest", 24, 32768)
	modelB.Digest = "sha256-model-b-digest-002"

	// Step 1: Load Model A
	c1, c1Cancel := context.WithCancel(ctx)
	ch1, err1 := s.getRunner(c1, modelA, opts, keepAlive, false, false, nil)
	select {
	case <-ch1:
	case err := <-err1:
		require.NoError(t, err)
	}
	c1Cancel()

	require.Eventually(t, func() bool {
		for _, lm := range s.loadedModels() {
			if lm.inFlight > 0 {
				return false
			}
		}
		return true
	}, time.Second, 5*time.Millisecond)

	// Step 2: Load Model B, forcing full eviction of Model A while keeping Host-RAM L2 store intact
	c2, c2Cancel := context.WithCancel(ctx)
	ch2, err2 := s.getRunner(c2, modelB, opts, keepAlive, false, false, nil)
	select {
	case <-ch2:
	case err := <-err2:
		require.NoError(t, err)
	}
	c2Cancel()

	_, statErr := os.Stat(dummyBlock)
	require.NoError(t, statErr, "Host-RAM L2 block store must survive full model eviction")

	require.Eventually(t, func() bool {
		for _, lm := range s.loadedModels() {
			if lm.inFlight > 0 {
				return false
			}
		}
		return true
	}, time.Second, 5*time.Millisecond)

	// Step 3: Hot-reload host_kv_cache_gb via POST /api/admin/config to 4.0 GiB before reloading Model A
	gin.SetMode(gin.TestMode)
	srv := &Server{sched: s}
	newGB := 4.0
	bodyBytes, err := json.Marshal(RuntimeAdminConfig{HostKVCacheGB: &newGB})
	require.NoError(t, err)
	wCfg := httptest.NewRecorder()
	cCfg, _ := gin.CreateTestContext(wCfg)
	cCfg.Request = httptest.NewRequest(http.MethodPost, "/api/admin/config", bytes.NewReader(bodyBytes))
	cCfg.Request.RemoteAddr = "127.0.0.1:54321"
	srv.UpdateAdminConfigHandler(cCfg)
	require.Equal(t, http.StatusOK, wCfg.Code)

	// Step 4: Reload Model A and verify identical HostKVCacheDir + ManifestDigest + updated 4 GiB HostKVCacheBytes
	c3, c3Cancel := context.WithCancel(ctx)
	ch3, err3 := s.getRunner(c3, modelA, opts, keepAlive, false, false, nil)
	select {
	case <-ch3:
	case err := <-err3:
		require.NoError(t, err)
	}
	defer c3Cancel()

	mu.Lock()
	require.Len(t, launches, 3)
	firstA := launches[0].cfg
	reloadedA := launches[2].cfg
	mu.Unlock()

	require.Equal(t, uint64(2.5*float64(format.GibiByte)), firstA.HostKVCacheBytes)
	require.True(t, firstA.HostKVCacheSet)
	require.Equal(t, l2Dir, firstA.HostKVCacheDir)
	require.Equal(t, "sha256-model-a-digest-001", firstA.ManifestDigest)

	require.Equal(t, uint64(4*format.GibiByte), reloadedA.HostKVCacheBytes)
	require.Equal(t, firstA.HostKVCacheDir, reloadedA.HostKVCacheDir)
	require.Equal(t, firstA.ManifestDigest, reloadedA.ManifestDigest)

	// Verify /api/ps exposes L2HitTokens & L2CachedBytes
	wPs := httptest.NewRecorder()
	cPs, _ := gin.CreateTestContext(wPs)
	cPs.Request = httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	srv.PsHandler(cPs)
	require.Equal(t, http.StatusOK, wPs.Code)

	var psResp api.ProcessResponse
	require.NoError(t, json.Unmarshal(wPs.Body.Bytes(), &psResp))
	var foundA *api.ProcessModelResponse
	for i := range psResp.Models {
		if strings.HasPrefix(psResp.Models[i].Name, "model-a-l2") {
			foundA = &psResp.Models[i]
			break
		}
	}
	require.NotNil(t, foundA)
	require.Equal(t, uint64(896), foundA.L2HitTokens)
	require.Equal(t, uint64(33554432), foundA.L2CachedBytes)

	// Step 5: Cancel scheduler lifecycle context and verify owned Host-RAM L2 directory is cleaned up
	c3Cancel()
	cancel()
	require.Eventually(t, func() bool {
		_, err := os.Stat(l2Dir)
		return os.IsNotExist(err)
	}, time.Second, 10*time.Millisecond)
}

func TestHostKVCacheDirFallsBackWhenShmTooSmall(t *testing.T) {
	t.Setenv("OLLAMA_HOST_KV_CACHE_DIR", "")
	// Requesting an astronomical 16 PiB budget exceeds any host /dev/shm tmpfs capacity and must fall back cleanly to os.TempDir().
	dir, owned := initHostKVCacheStoreDir(16 * 1024 * 1024 * format.GibiByte)
	require.True(t, owned)
	require.False(t, strings.HasPrefix(dir, "/dev/shm/"), "oversized budget must fall back from /dev/shm to TempDir, got %s", dir)
}
