# AGENTS.md — Engineering Guide for `GCoffland/ollama`

This file is the authoritative architectural and workflow guide for AI coding agents working in this repository (`CLAUDE.md` delegates here as well). Read this completely before modifying Go scheduler code, CMake files, or `llama.cpp` / `ggml` patches.

---

## 1. Repository Identity, Remotes & Branch Discipline

- **Fork Remote (`origin`):** `git@github.com:GCoffland/ollama.git` (default branch: `main`)
- **Upstream Remote (`upstream`):** `https://github.com/ollama/ollama.git`
- **Git Rules:**
  - **Never** push to `upstream` unless explicitly instructed by the user.
  - For multi-step feature or architectural work, inspect `git status` first and work on a dedicated feature branch off `main` before merging/pushing to `origin`.
  - Keep changes minimal, strictly scoped, and thoroughly verified with real build + test outputs.

---

## 2. Two-Tier Architecture & How This Fork Differs from Upstream `ollama/ollama`

Upstream Ollama `v0.40.17+` **retired** the legacy Go cgo `runner/ollamarunner`, `kvcache/`, and `ml/backend/ggml` inference paths for GGUF models (`mlxrunner/` is used solely for Apple Silicon MLX safetensors). **Do not edit legacy `runner/` or `kvcache/` packages expecting them to affect GGUF model serving.**

All GGUF inference runs through a **two-tier architecture**:

### Tier 1 — Go Control Plane (Repository Root)
- `envconfig/config.go` — Parses standard Ollama env vars plus fork settings: `OLLAMA_GPU_ONLY`, `OLLAMA_LAZY_MMPROJ`, `OLLAMA_SCHED_AGING_MS`, `OLLAMA_MAX_REPLICAS_PER_MODEL`, `OLLAMA_KV_VRAM_BUDGET`, `OLLAMA_SPLIT_MODE`, `OLLAMA_HOST_KV_CACHE_GB`, `OLLAMA_HOST_KV_CACHE_DIR`, and `~/.ollama/server.json` live reload overrides.
- `ml/device.go` & `discover/*` — Cross-vendor GPU discovery (`ROCm`, `CUDA`, `Vulkan`, `Metal`, `CPU`), free/total VRAM reporting, bundled `rocm_sysdeps/lib` + `llvm/lib` runtime library discovery, and device visibility env wiring.
- `server/sched.go`, `server/sched_replica.go`, & `server/vram_ledger.go` — Elastic multi-GPU scheduler & 5-Tier Virtualized GPU Page Table (`loaded map[string][]*runnerRef`):
  - Enforces `OLLAMA_GPU_ONLY` (100% GPU weights + projectors + KV + graph) and exact byte-level deficit tracking (`req.vmmRequiredDeficit`, including `autoFitRuntimeReserve`), preserving full `-b 2048 -ub 2048` batch sizes on VMM-capable discrete GPUs.
  - Manages the **5-Tier GPU Page Table** (`reclaimVRAMForLoad`): Tier 0 active runners (un-evictable) -> Tier 1 `POST /internal/vram/trim` unpinned VMM KV/RS slabs -> Tier 2 idle lazy `mmproj` reclaim -> Tier 3 `POST /internal/vram/park` zero-PCIe-write tail weight slab parking on idle donors -> Tier 4 runner eviction (or HTTP `503`/`507` if minimum requirements exceed total usable VRAM).
  - Spawns `1 -> N` replicas dynamically across GPUs with per-GPU VRAM reservations (`gpuReservations`), multi-GPU pooling, and fast-path concurrent slot dispatch (skipping redundant GPU discovery/telemetry polls when `len(compatibleReplicas) >= maxReplicas`).
  - Routes requests via a transfer-vs-recompute cost router using live EWMA PCIe H2D bandwidth (`measuredPCIeBytesPerMS` from `UnparkWeights`) and dynamic per-runner `kvBytesPerToken` (excluding parked runners from non-idle batching so wakeups always pass through `wakeParkedRunnerIfNeeded`), plus work-conserving batch-affinity, a $4 \times T_{\text{wake}}$ anti-thrash residency quantum, and starvation-free aging (`OLLAMA_SCHED_AGING_MS`, default `20000` ms).
  - Supersedes stale duplicate retries in `waitQueue` using unspoofable TCP `RemoteIP` + complete request payload digests (`enqueueWaiter`, gated on disconnected contexts or explicit retry headers `X-Stainless-Retry-Count`, `X-Retry-Count`, or `Idempotency-Key` so simultaneous parallel bursts and shared-gateway peers are never self-canceled), while `server/routes.go` returns HTTP `499` on `context.Canceled` with non-blocking `consumerDone` streaming cancellation.
  - Reports physical residency `Size == SizeVRAM` for 100%-GPU VMM models on `/api/ps` and `ollama ps` (`cmd/cmd.go`, displaying `100% GPU` or `100% GPU (X MiB parked)` alongside `vram_virtual_bytes`, `vram_parked_bytes`, and `vram_reclaimable_bytes`).
  - Supports zero-downtime config reload via `SIGHUP` (`server/signal_unix.go`) and localhost-only `GET / POST /api/admin/config` (`server/routes.go`), and manages the daemon-owned Host-RAM L2 directory (`/dev/shm` on Linux when `statfs` confirms free capacity `>= max(budget, 256 MiB)`, otherwise `os.TempDir()`).
- `llm/server.go` & `llm/llama_server.go` — Subprocess manager for `llama-server`:
  - Computes architecture- and quant-aware KV & recurrent VRAM (`ComputeKVBytesPerToken`, `ComputeRecurrentBytesPerSlot`, `ComputePagedKVTokensFromBudget`, `PredictServerVRAMForParallel`) across `f32`, `f16`/`bf16`, `f8_e4m3` (`fp8`), `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, hybrid recurrent models (`attention.recurrent_layers`, `full_attention_interval`, and `qwen35`/`qwen35moe`/`qwen3next` defaults), CPU-pinned `token_embd.weight` exclusion, lazy `mmproj` pre-flight headroom preservation, and built-in MTP `nextn_predict_layers` (`f16` draft KV).
  - Delegates final byte-exact slot/KV right-sizing under `OLLAMA_GPU_ONLY=true` to C++ `--fit gpu-only` (`--fit-target 256`, `--fit-ctx`, `--fit-min-slots`) and synchronizes authoritative post-load `fittedNumCtx`, `fittedNumParallel`, `totalLayers`, `gpuLayers`, per-device `vramByDevice`, and VMM virtual/mapped/parked state from `GET /internal/vram/status` JSON (`syncAuthoritativeVRAMStatus`, gating `--log-verbosity 4` behind `OLLAMA_DEBUG`).
  - Credits unmapped VMM KV/RS, lazy `mmproj`, and parked tail-weight slabs proportionally back to GPU `FreeMemory` in `GetDeviceInfos()`, and exposes `GetVRAMStatus`, `TrimVRAM`, `ParkWeights`, and `UnparkWeights` (`/internal/vram/{status,trim,park,unpark}`).
  - Validates Tensor Parallelism divisibility (`ValidTPWorldSizes`, `SelectMultiGPUSplitMode`) against attention KV heads and tensor quantization block sizes, passing `--split-mode tensor` (`tp`, with `--fit off` since C++ `--fit` does not support `SPLIT_MODE_TENSOR`) or `--split-mode layer`, `--kv-unified`, `LLAMA_PAGED_KV=1`, `--mmproj-lazy`, and Host-RAM L2 env vars to `llama-server`.
  - Attributes `Meta(...)` sharded tensor buffers across `ROCm`, `CUDA`, `Vulkan`, `Metal` (`MTL`), `SYCL`, `MUSA`, and `CANN` backends, and polls `/props` + `/internal/vram/status` for live KV/Radix/L2/VMM telemetry exposed on `/api/ps` (`api/types.go`).

### Tier 2 — Native C++ / GGML Data Plane (`llama.cpp` + `llama/compat/*.patch`)
`llama.cpp` (pinned at commit `467be7e23` / `b13269` in `CMakeLists.txt`) is fetched into `build/_deps/llama_cpp-src` and patched deterministically in numeric order by `cmake/apply-git-patches.cmake`:

1. `llama/compat/001-llama-cpp-hooks.patch` (+ `llama-ollama-compat.{h,cpp}`)
   - Upstream Ollama GGUF metadata/tensor loader hooks, including Qwen3.5/Qwen3.8 inline Multi-Token Prediction (`mtp.*` / `nextn_predict_layers`) translation for `--spec-type draft-mtp`.
2. `llama/compat/002-gfx908-mi100.patch` (**STRICTLY MI100 / `gfx908` / CDNA1 SCOPED**)
   - ROCm 6.2–10.2 compatibility, Wave64 DPP reductions, CDNA1 32-row MFMA FlashAttention (`head_dim <= 512`, `M=2..5` MTP decode threshold), vectorized `gfx908` dequantizers, `M=2` MMVQ kernels (`vecdotq.cuh`), CDNA1 `gated-delta-net-mma.cu` `#pragma nounroll`, fused `IQ4_NL` SwiGLU (`iq4-nl-fused.cuh`), and rocBLAS Tensile GEMM autotuner (with automatic stale ROCm-header rewrite on invalidation).
3. `llama/compat/003-paged-radix-kv.patch` (**100% Hardware- & Vendor-Agnostic**)
   - 16-token physical block-paged KV pool & reference-counted LRU RadixAttention tree (`src/llama-kv-page-pool.h`), cross-vendor `kv_rows` (`KQV->src[5]`) FlashAttention unlock (`ggml/src/ggml-cuda/fattn*.{cu,cuh}`), speculative `ctx_tgt`+`ctx_dft` Radix sync, MTP `ctx_dft` prefill batch graph pre-reservation (`common/speculative.cpp`), and hybrid recurrent (`r_l`/`s_l`) + MTP boundary checkpoints.
4. `llama/compat/004-tensor-parallel.patch` (**100% Hardware- & Vendor-Agnostic**)
   - `--split-mode tensor` (`Meta` backend), `GGML_CUDA_NCCL` / `GGML_HIP_RCCL` CMake wiring (`llama/server/CMakeLists.txt`), pre-BF16 GPU FP32 `ncclFloat` fast path (`any_no_hw_bf16` for pre-Ampere NVIDIA & AMD CDNA1/RDNA1/RDNA2), quantized KV-head sharding, and N-GPU direct P2P AllReduce fallback (`ggml-cuda.cu` / `allreduce.cu`) when NCCL/RCCL is absent.
5. `llama/compat/005-host-l2-kv-offload.patch` (**100% Hardware-, Vendor- & OS-Agnostic**)
   - Bounded Host-RAM L2 KV & recurrent checkpoint cache (`src/llama-kv-l2-store.h`), pinned host DMA staging (`src/llama-kv-cache.cpp`), zero-copy `std::shared_ptr` recurrent checkpoint handoff, dynamic host-RAM-scaled checkpoint cap (`LLAMA_KV_MAX_CKPT_MB`), mid-prefill stall elimination (`flush_l2 = false` during `pre_decode()`), and exact tokenized KV-page admission deferral (`queue_tasks.defer` / `pop_deferred_task`) in `tools/server/server-context.cpp`.
6. `llama/compat/006-gpu-only-exact-fit.patch` (**100% Hardware-, Vendor- & OS-Agnostic**)
   - Exact C++ `no_alloc` GPU-only graph/KV/slot fitter (`--fit gpu-only` / `--fit-min-slots` in `common/fit.cpp`, `common/common.cpp`, `common/arg.cpp`) measuring trunk weights, 16-token paged KV, recurrent `RS` slot buffers, speculative/MTP `ctx_dft`, and compute graphs per GPU while forbidding CPU layer spill; `mtmd_model` GPU buffer-size logging (`tools/mtmd/mtmd-model.cpp`); and per-device runtime HIP VMM compatibility gating (`ggml/src/ggml-cuda/ggml-cuda.cu`, `GGML_HIP_VMM` override + automatic `ggml_cuda_pool_leg` fallback on RDNA4 `gfx12*` `#32350` and integrated AMD APUs).
7. `llama/compat/007-vmm-elastic-paging.patch` (**100% Hardware-, Vendor- & OS-Agnostic**)
   - Demand-paged `2 MiB`-slab VMM virtual buffers for KV cache, recurrent `RS` memory, and read-only GGUF weight tail-slab parking/unparking (`2 x 16 MiB` double-buffered pinned host DMA wakeups); thread-safe lazy multimodal projector loading/reclaim (`--mmproj-lazy`); authoritative `/internal/vram/{status,trim,park,unpark}` JSON endpoints; lazy warm-slot VRAM retention (keeping completed slot KV/RS resident until pages are needed or `vram/trim` runs, with draft-clamped `recompute_needed_pages` and looped `try_clear_idle_slots()` pre-decode headroom guards); periodic coarse Radix recurrent/MTP prefill checkpoints (`LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT`, default `1024`, `0` disables); warm-slot global Radix/L2 peek fallback (`llama_kv_radix_peek_match`); and 128K-token VMM FlashAttention `sched_reserve` (`src/llama-kv-cache.cpp`).

---

## 3. Non-Negotiable Architectural & Portability Invariants

1. **Strict Hardware/Vendor Boundary:**
   - MI100 (`gfx908` / CDNA1) kernel workarounds and ROCm `.deb` packaging belong **exclusively** in `llama/compat/002-gfx908-mi100.patch` and `scripts/build-deb.sh` (`scripts/build_deb.sh` is a thin compatibility wrapper).
   - Everything else (all Go packages, `CMakeLists.txt`, `cmake/*.cmake`, `llama/server/CMakeLists.txt`, and patches `003..007`) MUST remain completely vendor-, architecture-, VRAM-, GPU-count-, and OS-agnostic (working cleanly on NVIDIA CUDA + NCCL, newer AMD MI250/MI300/RDNA, Apple Metal/macOS, Windows, and CPU-only builds).
   - Patches `001 + 003 + 004 + 005 + 006 + 007` MUST apply cleanly onto upstream `llama.cpp` `467be7e23` **even without `002-gfx908-mi100.patch`** (no symbol or diff-context dependency on `002`), as well as `001..007` with `002`.
   - HIP Virtual Memory Management (`-DGGML_HIP_NO_VMM=OFF`, `ggml_cuda_pool_vmm`) is enabled by `scripts/build-deb.sh` whenever discrete CDNA / RDNA1–3 targets are included, while `ggml_cuda_init()` (`006-gpu-only-exact-fit.patch`) and Go's `hasVMMCapableDiscreteGPU()` enforce a per-device runtime fallback on RDNA4 (`gfx12*`, `llama.cpp #32350`) and integrated GPUs/APUs (`prop.integrated != 0`), overridable via `GGML_HIP_VMM=0|1`.
2. **Leave Data Resident in VRAM Until Space Is Needed & Avoid Mid-Prefill Stalls:**
   - Never preemptively wipe warm idle slot KV/recurrent state or unmap VMM slabs on turn completion; retain warm slot state in VRAM until another sequence needs pages or the Go 5-tier VRAM broker explicitly invokes `POST /internal/vram/trim` / `park` under real memory pressure.
   - Never flush D2H Host-RAM L2 blocks synchronously during `pre_decode()` (`flush_l2` must stay `false` in `pre_decode()`, and periodic mid-prefill Radix checkpoints stay coarse at `>= 512` tokens, default `1024`, or `0` to disable via `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT`).
3. **Strict 5-Tuple L2 Cache Keying:**
   - Host-RAM L2 blocks must remain strictly keyed by `(model_digest, kv_quant_type [including v_trans & rotation], tp_rank, tp_world_size, prefix_block_hash)` so incompatible blocks are never restored.
4. **Two-Layer KV-Budget Admission Control:**
   - A single request exceeding total runner `n_ctx` must return an upfront HTTP `400` (`exceed_context_size_error`), whereas concurrent requests that individually fit within `kv_total_tokens` but collectively exceed currently free + evictable KV pages MUST queue cleanly (never fail with HTTP `500`), and client-canceled requests must return HTTP `499`.

---

## 4. Modifying `llama.cpp` / `ggml` C++ Code & Updating `llama/compat/*.patch`

**CRITICAL:** `build/_deps/llama_cpp-src` is managed by CMake `ExternalProject` (`ollama-llama-cpp-source` in `cmake/local.cmake`) and `cmake/apply-git-patches.cmake`, which records SHA-256 stamps of both the patch files AND the patched working tree (`.git/ollama-patches/*.sha256`).
- If you edit files directly inside `build/_deps/llama_cpp-src` without exporting those edits back to `llama/compat/00X-*.patch` and synchronizing `.git/ollama-patches/`, the next top-level build can detect a stamp mismatch or overwrite/conflict your working tree.
- Whenever you add a **new untracked file** in a patch (`iq4-nl-fused.cuh` in `002`, `src/llama-kv-page-pool.h` in `003`, `src/llama-kv-l2-store.h` in `005`, `src/llama-ext.h` in `007`), remember `git add -N <new_file>` before running `git diff` so the new file is included in the exported patch!

### Recommended Clean Worktree Patch Regeneration Workflow
Run from the repository root (`REPO_ROOT="$(git rev-parse --show-toplevel)"`), keeping your shell cwd in `${REPO_ROOT}` and using `git -C` for temporary worktrees:

```bash
REPO_ROOT="$(git rev-parse --show-toplevel)"

# 1. Create a clean detached worktree at the pinned llama.cpp base commit (467be7e23)
git -C "${REPO_ROOT}/build/_deps/llama_cpp-src" worktree add --detach /tmp/llama-restack 467be7e23

# 2. Apply patches sequentially as local commits (c001 -> c002 -> c003 -> c004 -> c005 -> c006 -> c007),
#    make or copy your edits at the target layer, and re-export the modified patch(es):
#    - Use `git -C /tmp/llama-restack diff -U2 <prev_commit>` for 004 if touching ggml-hip/CMakeLists.txt
#      so diff context does not overlap 002's hip_VERSION line.

# 3. Verify Check A (full 001..007 stack via apply-git-patches.cmake, fresh + idempotent):
git -C "${REPO_ROOT}/build/_deps/llama_cpp-src" worktree add --detach /tmp/llama-verify-full 467be7e23
cmake -E chdir /tmp/llama-verify-full cmake \
  -DPATCH_DIR="${REPO_ROOT}/llama/compat" -DPATCH_LABEL=verify \
  -P "${REPO_ROOT}/cmake/apply-git-patches.cmake"
cmake -E chdir /tmp/llama-verify-full cmake \
  -DPATCH_DIR="${REPO_ROOT}/llama/compat" -DPATCH_LABEL=verify \
  -P "${REPO_ROOT}/cmake/apply-git-patches.cmake"
diff -rq --exclude=.git --exclude=ui --exclude=compile_commands.json --exclude=.cache --exclude=.serena \
  /tmp/llama-verify-full "${REPO_ROOT}/build/_deps/llama_cpp-src"

# 4. Sync verified stamps into build/_deps/llama_cpp-src so incremental Ninja builds stay fast:
WT_GIT_DIR="$(git -C /tmp/llama-verify-full rev-parse --git-dir)"
rm -f "${REPO_ROOT}/build/_deps/llama_cpp-src/.git/ollama-patches/"*.sha256
cp -f "${WT_GIT_DIR}/ollama-patches/"* "${REPO_ROOT}/build/_deps/llama_cpp-src/.git/ollama-patches/"

# 5. Verify Check B (generic non-MI100 stack 001 + 003 + 004 + 005 + 006 + 007 WITHOUT 002):
git -C "${REPO_ROOT}/build/_deps/llama_cpp-src" worktree add --detach /tmp/llama-verify-generic 467be7e23
git -C /tmp/llama-verify-generic apply "${REPO_ROOT}/llama/compat/001-llama-cpp-hooks.patch"
git -C /tmp/llama-verify-generic apply "${REPO_ROOT}/llama/compat/003-paged-radix-kv.patch"
git -C /tmp/llama-verify-generic apply "${REPO_ROOT}/llama/compat/004-tensor-parallel.patch"
git -C /tmp/llama-verify-generic apply "${REPO_ROOT}/llama/compat/005-host-l2-kv-offload.patch"
git -C /tmp/llama-verify-generic apply "${REPO_ROOT}/llama/compat/006-gpu-only-exact-fit.patch"
git -C /tmp/llama-verify-generic apply "${REPO_ROOT}/llama/compat/007-vmm-elastic-paging.patch"

# 6. Clean up temporary worktrees:
git -C "${REPO_ROOT}/build/_deps/llama_cpp-src" worktree remove --force /tmp/llama-restack
git -C "${REPO_ROOT}/build/_deps/llama_cpp-src" worktree remove --force /tmp/llama-verify-full
git -C "${REPO_ROOT}/build/_deps/llama_cpp-src" worktree remove --force /tmp/llama-verify-generic
```

---

## 5. Mandatory Build, Packaging & Test Workflow

### A. Build Prerequisites & Full Top-Level Debian Packaging (`scripts/install-build-deps.sh` & `scripts/build-deb.sh`)
- **Host / CI Toolchain Setup (`scripts/install-build-deps.sh`):** Idempotently installs C/C++ build tools, Go `1.26.11`, `g++-13`/`libstdc++-13-dev` on Ubuntu 24.04, and (with `--with-rocm --arch <gfx_arch>`) the architecture-scoped AMD ROCm `10.2` packages (`amdrocm-base10.2`, `amdrocm-runtime-dev10.2`, `amdrocm-blas-dev10.2`, `amdrocm-blas10.2-<arch>`, `amdrocm-rccl-dev10.2`, `amdrocm-rccl10.2-<arch>`) from `stable.repo.amd.com` pinned at `Pin-Priority: 600` under `/opt/rocm/core-10.2`.
- **Never stop after building sub-targets (`build/llama-server-rocm_v7_2`, `build/llama-server-local`, or `go build`) alone.** Always verify the full top-level superbuild + Debian package pipeline end-to-end from the repository root:

```bash
bash scripts/build-deb.sh --build
```
This runs the top-level CMake ExternalProject patch/configure/build steps for `ollama-llama-server-local` (multi-ISA CPU backend) and `ollama-llama-server-rocm_v7_2` (ROCm 10.2 HIP + RCCL + HIP VMM backend when ROCm SDK is installed), links `libglibc236_compat.a` (`-lm`) via `CMAKE_{SHARED,MODULE,EXE}_LINKER_FLAGS` (`libc6 >= 2.34`), pins `HIPCXX` and `CMAKE_HIP_COMPILER` to ROCm's `clang++` (`--gcc-install-dir` locked to GCC 13/12), sets portable `$ORIGIN` `RPATH`/`RUNPATH` entries across `rocm_sysdeps/lib` and `llvm/lib`, preserves `.rocm_kpack_ref` ELF section layouts during stripping, bundles `rocm_sysdeps` and `.kpack` device archives, compiles the `ollama` Go binary, and emits 5 self-contained `< 95 MB` `.deb` packages under `./dist-deb/` (`ollama` + `ollama-rocm-{hip,blas,rccl,comgr}`).

### B. Automated GitHub Pages APT Pipeline (`.github/workflows/apt-repo.yml`)
- Triggered on `v*` tag pushes and manual `workflow_dispatch` (`ubuntu-24.04` runner; upstream's `release.yaml` and `latest.yaml` are gated to `ollama/ollama`). Builds `./dist-deb/*.deb`, retains the latest 2 versions per `(Package, Architecture)`, signs `InRelease` + `Release.gpg` with SHA-512 via `secrets.APT_GPG_PRIVATE_KEY`, exports binary `pubkey.gpg`, and force-pushes a single-commit `--orphan gh-pages` branch.

### C. Building on Generic CUDA / ROCm / macOS / CPU Hosts
```bash
cmake -B build .
cmake --build build --parallel
go build .
```

### D. Go Static Analysis & Race Detector Tests (Required Before Every Commit)
All Go CLI, discovery, scheduler, runner, and config changes MUST pass `go vet` and `-race` (`-p 1` serializes package binaries so `./discover`, `./llm`, and `./server` live GPU tests do not contend simultaneously for `llama-server` subprocess VRAM):
```bash
go vet ./api/... ./cmd/... ./discover/... ./envconfig/... ./llm/... ./server/...
go test -p 1 -race -count=1 ./cmd ./discover/... ./envconfig/... ./llm/... ./server/...
```

### E. Live Runtime Verification Notes
- When running live GPU integration tests with `./ollama serve`, always bind an isolated test port (`OLLAMA_HOST=127.0.0.1:<ephemeral_port>`) and isolated temporary `OLLAMA_HOST_KV_CACHE_DIR`, and ensure all spawned `ollama` / `llama-server` test processes are terminated on exit.
- On multi-tenant GPU hosts where another workload may hold part of GPU VRAM, check `rocm-smi --showmeminfo vram` / `nvidia-smi` before running large-model full-VRAM tests.
