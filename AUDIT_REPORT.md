# Phase 0 Architecture & Baseline Audit Report

## 1. Git Repository & Branch State
- **Repository Root:** `/root/ollama`
- **Remotes:**
  - `origin`: `git@github.com:GCoffland/ollama.git`
  - `upstream`: `https://github.com/ollama/ollama.git`
- **Upstream Base Commit:** `2709ddf2` (`ollama/ollama` `main`, `v0.40.17`, `LLAMA_CPP_VERSION=b13269`)
- **Fork Base Commit (`main`):** `98b3ce33` (`rocm(gfx908): add CDNA1 MI100 HIP kernel port and .deb packager`)
- **Active Feature Branch:** `feat/full-multigpu-paged-kv` (branched cleanly from `98b3ce33` with zero uncommitted changes on `main`).

---

## 2. Inventory of Existing Local Modifications (`upstream/main..98b3ce33`)
Diffing `upstream/main` (`2709ddf2`) against `98b3ce33` touches exactly 3 files (`2,804` insertions, `1` deletion), all of which MUST be preserved intact:

1. `cmake/apply-git-patches.cmake`
   - Adds a `git apply --3way --whitespace=nowarn` fallback when applying ordered `llama/compat/*.patch` files during CMake `FetchContent` setup.
2. `llama/compat/002-gfx908-mi100.patch` (`2,416` lines across 15 files in `llama.cpp` `b13269`)
   - `ggml/src/ggml-hip/CMakeLists.txt`: Restores ROCm 6.2 (`hip_VERSION >= 6.2`) support for AMD Instinct MI100 (`gfx908`).
   - `ggml/src/ggml-cuda/vendors/hip.h`: Guards OCP FP8 typedefs (`__hip_fp8_e4m3`, `FP8_AVAILABLE`) behind `#if HIP_VERSION >= 60300000` for ROCm 6.2 compatibility.
   - `ggml/src/ggml-cuda/common.cuh`: CDNA1 Wave64 `ggml_hip_move_dpp_f32` and `warp_reduce_sum_dpp<64>` reductions with 64-bit `0xffffffffffffffffULL` masks.
   - `ggml/src/ggml-cuda/concat.cu`: Flat 1D concat kernel for narrow tensors.
   - `ggml/src/ggml-cuda/convert.cu`: Vectorized `gfx908` block dequantizers (`q4_K`, `q5_K`, `q6_K`, `q4_0`, `q8_0`, `iq4_nl`, `iq4_xs`).
   - `ggml/src/ggml-cuda/fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn-vec.cuh`, `fattn.cu`:
     - CDNA1 32-row KV tile (`nbatch_fa = 32`, 24 KiB LDS -> 2 blocks/CU), `DKQp` padding, float `VKQ_C` tile sizing fix.
     - `GGML_HIP_FATTN_MMA_DECODE_THRESH=8` on CDNA1 so Multi-Token Prediction (`draft-mtp`, `M=2..5`) decode hits MFMA tensor cores rather than `flash_attn_tile`.
     - `GGML_HIP_FATTN_MMA_HS512` enabling MFMA up to `head_dim = 512`.
   - `ggml/src/ggml-cuda/mmvf.cu`, `mmvq.cu`, `vecdotq.cuh`:
     - CDNA1 256-thread MMVF unlock, 2-row MMVQ decode dispatch, `M=2` multi-column MTP verification kernels, branchless `Q4_K`/`Q5_K` scale extraction, 2-instruction `v_dot4_i32_i8` (`dp4a`) `Q6_K` vecdot.
   - `ggml/src/ggml-cuda/iq4-nl-fused.cuh`, `fusion.cu`, `ggml-cuda.cu`:
     - Custom CDNA1 `IQ4_NL` fused gate+up+SwiGLU kernel, `M=2` gate+up fusion guard, and in-process rocBLAS Tensile GEMM autotuner (`GGML_HIP_GEMM_AUTOTUNE_GFX908`) with TSV caching.
3. `scripts/build_deb.sh` (`379` lines)
   - Portable `.deb` package builder (`dist/ollama_<ver>-1_amd64.deb`) generating a 23 KiB `librocsolver.so.0` C symbol stub at build time and bundling standalone ROCm runtime + `gfx908` Tensile libraries.

### MTP (Multi-Token Prediction) Architecture Inventory
- In `llm/llama_server.go` (`hasMTPDraft`, `appendDraftArgs`) and `llama/compat/llama-ollama-compat.cpp` (`handle_qwen35`), Ollama detects inline `nextn_predict_layers > 0` or `mtp.*` tensors (e.g., Qwen3.5 / Qwen3.8 GGUFs) and passes `--spec-type draft-mtp --spec-draft-n-max <N> --spec-draft-backend-sampling` to `llama-server`.
- Preserving MTP requires keeping `--spec-type draft-mtp`, `llama-ollama-compat.cpp` MTP tensor translation, `002-gfx908-mi100.patch` `M=2` MMVQ + MFMA decode threshold optimizations, and ensuring draft context / recurrent state checkpoints remain synchronized with target KV/Radix state.

---

## 3. Active Runner & KV-Cache Stack Identification
Upstream Ollama `v0.40.17` has **completely retired** the legacy Go cgo `runner/ollamarunner` + `kvcache/` + `ml/backend/ggml` stack for GGUF models (`mlxrunner/` is used solely for Apple Silicon MLX safetensors). All GGUF inference on Linux/Windows (ROCm, CUDA, Vulkan, CPU) executes through a **two-tier architecture**:

1. **Tier 1 — Go Control Plane (`/root/ollama`):**
   - `envconfig/config.go`: Environment & `~/.ollama/server.json` configuration parsing.
   - `discover/*` & `ml/device.go`: Hardware-agnostic GPU enumeration (`ROCm`, `CUDA`, `Vulkan`, `Metal`, `CPU`), VRAM probing, and device-visibility environment generation (`ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, `GGML_VK_VISIBLE_DEVICES`).
   - `server/sched.go` & `server/routes.go`: Model lifecycle scheduler (`Scheduler`), VRAM fit prediction, eviction, HTTP request routing, and `/api/ps` (`PsHandler`). Currently `Scheduler.loaded` is a single-instance map (`map[string]*runnerRef`), limiting each model to at most 1 runner instance regardless of available GPUs.
   - `llm/server.go` & `llm/llama_server.go`: `LlamaServer` interface and `llamaServerRunner` subprocess manager wrapping `llama-server` over localhost HTTP, parsing startup memory/layer logs (`memoryParsingWriter`), and estimating memory (`PredictServerVRAM`).

2. **Tier 2 — Native C++/GGML/GPU Data Plane (`llama.cpp` `b13269` fetched into `build/_deps/llama_cpp-src` and patched via `llama/compat/*.patch`):**
   - `tools/server/*`: `llama-server` HTTP daemon, continuous batching loop (`server-context.cpp`), request queue (`server-queue.cpp`), slot scheduler (`server-slot-sched.cpp`), and prompt checkpoint cache (`server_prompt_cache`).
   - `src/llama-kv-cache.{h,cpp}`, `src/llama-kv-cells.h`: KV cache cell allocator (`llama_kv_cache`) supporting unified (`--kv-unified`) and per-sequence row lists (`ggml_flash_attn_ext_rows` / `fused_kv_rows`).
   - `src/llama-memory-recurrent.{h,cpp}` & `src/llama-memory-hybrid*.{h,cpp}`: Hybrid causal + recurrent (`r_l` conv + `s_l` SSM/Gated-DeltaNet) memory modules with `state_write` / `state_read` serialization used by `common_prompt_checkpoint`.
   - `ggml/src/ggml-cuda/fattn*.{cu,cuh}`: GPU FlashAttention kernels (`fattn-mma-f16.cuh`, `fattn-vec.cuh`, `fattn-tile.cuh`). Notably, `use_kv_rows` indirect row-table lookup (`src[5] = kv_rows`) is already templated in `fattn-tile.cuh`, `fattn-vec.cuh`, and `fattn-common.cuh`, but gated off on ROCm/HIP by `if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask))` in `fattn.cu:839`.
   - `src/llama-model.cpp` (`LLAMA_SPLIT_MODE_TENSOR`) & `ggml/src/ggml-cuda/{ggml-cuda.cu,allreduce.cu}`: Meta-backend Tensor Parallelism (`--split-mode tensor`) sharding attention QKV/O, MLP gate/up/down, and KV heads across `N` devices with `ggml_backend_cuda_comm_context` (`NCCL`/`RCCL` when compiled with `GGML_USE_NCCL`, or `allreduce.cu` fallback). Currently `llama/server/CMakeLists.txt` does **not** enable `GGML_HIP_RCCL=ON` (nor `GGML_CUDA_NCCL=ON` explicitly), `ggml-cuda.cu`'s NCCL large-tensor path forces `BF16` conversion, `allreduce.cu`'s non-NCCL fallback asserts `n_backends == 2` and bounces through host RAM instead of P2P, and `llm/llama_server.go` only knows `--split-mode none` vs default `layer`.

---

## 4. Toolchain, SDK & Hardware Verification
All required Go, C++, CMake, ROCm/HIP, and RCCL headers/libraries are installed and verified locally:

- **Go:** `go1.26.11 linux/amd64` (`/usr/local/go/bin/go`)
- **CMake / Ninja:** `cmake 3.28.3`, `ninja 1.11.1`
- **HIP / ROCm Compiler:** `hipcc` `HIP version: 6.2.41134-65d174c3e` (`AMD clang 18.0.0git roc-6.2.4`)
- **BLAS / Solver:** `rocblas-dev 4.2.4.60204`, `hipblas-dev 2.2.0.60204`, `hipblaslt-dev 0.8.0.60204`, `rocsolver-dev 3.26.2.60204`
- **RCCL Collectives SDK:** `rccl 2.20.5.60204` + `rccl-dev 2.20.5.60204` (`/opt/rocm/include/rccl/rccl.h`, `/opt/rocm/lib/librccl.so.1.0.60204`)
- **Native `llama.cpp` `b13269` Sources:** Present at `/root/ollama/build/_deps/llama_cpp-src`; patchable reproducibly via `llama/compat/*.patch`.
- **Validation GPU Hardware (`devbox`):** 1× physical AMD Instinct MI100 (`gfx908`, 32 GiB HBM2, shared with live `ollama.infra` container; ~8.5 GiB free VRAM available for `devbox` validation tests). Multi-GPU scheduler tests use mocked N-GPU topologies (`go test -race ./server/...`), and multi-rank Tensor Parallelism (`TP=2`, `TP=4`) native GPU kernel tests can also run directly on the MI100 via `GGML_CUDA_DEVICES=2` / `4` virtual device ranks as well as physical multi-GPU P2P/RCCL paths.

---

## 5. Phase 0 Baseline Build, Race Tests & Greedy Numerical Snapshot

### Baseline Native + Go Build & Race Tests
- Full CMake + Ninja + Go + `.deb` build (`ollama 0.40.17` + `libggml-hip.so` for `gfx908`): **PASS** (`exit 0`).
- `go test -race ./envconfig/... ./server/...`: **PASS** (`envconfig` `1.044s`, `server` `19.836s`).

### Baseline Greedy Numerical Equivalence & Throughput Snapshot (MI100 `gfx908`, `temperature=0`, `top_k=1`, `seed=42`, `num_ctx=2048`)
1. **Pure Causal Transformer — `qwen2.5:0.5b` (`arch=qwen2`)**
   - `short_fact` (44 prompt tok -> 17 eval tok): `441.2 tok/s` prefill, `216.4 tok/s` decode
     - Greedy output: `"The capital of France is Paris, and the chemical symbol for gold is Au."`
   - `shared_prefix_a` (155 prompt tok -> 6 eval tok): `1465.5 tok/s` prefill, `264.2 tok/s` decode
     - Greedy output: `"PCIe Gen4 switch"`
   - `shared_prefix_b` (156 prompt tok -> 9 eval tok): `12305.8 tok/s` cached prefill, `261.5 tok/s` decode
     - Greedy output: `"The PCIe switch generation is 4."`

2. **Hybrid Causal + Gated DeltaNet Recurrent — `qwen3.5:0.8b` (`arch=qwen35`, vision + hybrid GDN)**
   - `short_fact` (27 prompt tok -> 17 eval tok): `284.2 tok/s` prefill, `127.4 tok/s` decode
     - Greedy output: `"The capital of France is Paris, and the chemical symbol for gold is Au."`
   - `shared_prefix_a` (138 prompt tok -> 10 eval tok): `987.1 tok/s` prefill, `127.4 tok/s` decode
     - Greedy output: `"PCIe Gen4 Switch Connects Accelerators"`
   - `shared_prefix_b` (139 prompt tok -> 7 eval tok): `2977.5 tok/s` cached prefill, `136.6 tok/s` decode
     - Greedy output: `"PCIe Gen 4 Switch"`

3. **Hybrid Causal + Gated DeltaNet Text-Only — `qwen3.5-gfx908-test:latest` (`arch=qwen35`)**
   - `short_fact` (27 prompt tok -> 17 eval tok): `207.3 tok/s` prefill, `216.5 tok/s` decode
     - Greedy output: `"The capital of France is Paris, and the chemical symbol for gold is Au."`
   - `shared_prefix_a` (138 prompt tok -> 6 eval tok): `1013.3 tok/s` prefill, `232.1 tok/s` decode
     - Greedy output: `"PCIe Gen4 Switch"`
   - `shared_prefix_b` (139 prompt tok -> 5 eval tok): `2678.3 tok/s` cached prefill, `237.4 tok/s` decode
     - Greedy output: `"Gen 4 switch"`

---

## 6. Architectural Map for Phases 1–5
- **Phase 1 (`OLLAMA_GPU_ONLY`):** Add `envconfig.GpuOnly` (`default=false`), enforce 100% GPU placement (zero CPU layer spill, zero CPU projector fallback, explicit rejection when `NumGPU == 0`, no discrete/GPU devices exist, or required weights + minimum KV + batch graph exceed available GPU VRAM even after idle eviction), returning `api.StatusError` HTTP `503`/`507` with human-readable + byte-exact required vs. available VRAM details.
- **Phase 2 (Elastic Multi-GPU Replica Scheduler + Priority Queue + Live Config Reload):** Upgrade `Scheduler.loaded` to `map[string][]*runnerRef` with per-GPU atomic/mutex VRAM reservation accounting, cache-locality + free-KV load-aware replica selection, dynamic 1->N single-GPU replica spawning, `X-Ollama-Priority: high|normal|low` priority waiting queue with cancellation, multi-GPU pooling/eviction for >1-GPU models, `SIGHUP` + localhost `POST /api/admin/config` live reload, and per-replica GPU/KV/inFlight visibility in `/api/ps`.
- **Phase 3 (True PagedAttention + RadixAttention LRU Prefix Tree + Hybrid GDN Checkpoints):** Patch `llama.cpp` (`003-paged-radix-kv.patch`) to unlock `ggml_flash_attn_ext_rows` (`kv_rows` page-table indirection) on ROCm/HIP (`CDNA` MFMA, `fattn-vec`, `fattn-tile`) and CPU/CUDA, implement 16-token block-paged KV virtual memory (`OLLAMA_KV_VRAM_BUDGET`) with zero-copy reference-counted LRU RadixAttention physical block sharing across concurrent slots, attach hybrid recurrent state (`r_l`/`s_l`) snapshots to Radix block branch nodes for exact Gated-DeltaNet/SSM prefix reuse, dynamically admit sequences based on free/evictable pages (eliminating static `OLLAMA_NUM_PARALLEL × num_ctx` partitioning), and expose live block/prefix telemetry to `server/sched.go`.
- **Phase 4 (True Tensor Parallelism `TP=N`):** Enable `GGML_HIP_RCCL=ON` / `GGML_CUDA_NCCL=ON` in `llama/server/CMakeLists.txt` (and bundle `librccl.so.1` in `scripts/build_deb.sh`), add CDNA1-safe FP16/FP32 RCCL reduction + N-device direct P2P (`hipMemcpyPeerAsync`/`cudaMemcpyPeerAsync` + virtual-device stream) AllReduce in `ggml-cuda`, support quantized KV cache heads under `LLAMA_SPLIT_MODE_TENSOR`, and integrate `split_mode` (`auto`/`tp`/`layer`) into `Scheduler` & `llamaServerRunner`.
- **Phase 5 (Bounded Host-RAM L2 KV-Cache Offloading):** Implement `OLLAMA_HOST_KV_CACHE_GB` process-shared Host-RAM LRU block & recurrent-checkpoint cache keyed by `(model_digest, kv_quant_type, tp_rank, tp_world_size, prefix_block_hash)` with async background DMA write-through, zero-stall GPU eviction, and cross-eviction / cross-replica DMA block restore.
