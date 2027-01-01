<p align="center">
  <a href="https://ollama.com">
    <img src="https://github.com/ollama/ollama/assets/3325447/0d0b44e2-8f4a-4e99-9b52-a5c1c741c8f7" alt="ollama" width="200"/>
  </a>
</p>

# Ollama (`GCoffland/ollama` High-Performance Serving Fork)

Start building with open models. Access the latest releases locally or in the cloud with complete privacy.

> **Fork Notice:** This repository (`GCoffland/ollama`) is an enhanced serving fork of [`ollama/ollama`](https://github.com/ollama/ollama) built for **long-context agentic/coding workloads, elastic multi-GPU scheduling, Paged/Radix KV caching, multi-GPU Tensor Parallelism, bounded Host-RAM L2 KV offloading, and AMD Instinct MI100 (`gfx908`) ROCm acceleration** — while remaining hardware-, VRAM-, and vendor-agnostic across NVIDIA CUDA, AMD ROCm (CDNA1/CDNA2/CDNA3/RDNA), Vulkan, Apple Metal, and CPU builds.

## Fork Features & Enhancements

### 1. Hard GPU-Only Placement (`OLLAMA_GPU_ONLY=true` Default), Virtualized VMM Memory & 5-Tier Page Table
- Enforces **100% GPU residency by default** (`OLLAMA_GPU_ONLY=true`; set `OLLAMA_GPU_ONLY=false` to opt out) for model weights, multimodal projectors (`mmproj`), KV cache pools, recurrent state buffers, MTP draft contexts, and compute graphs.
- **Shared-Resource Runners & Per-Request `num_ctx` Reuse:** Loaded runners treat `options.num_ctx` as a per-request token budget rather than restarting `llama-server` whenever a request asks for $\le$ the runner's logical capacity, with no artificial hardcoded maximum context ceiling.
- **Demand-Paged VMM KV/RS Slabs & Zero-PCIe-Write Partial Weight Parking (`007-vmm-elastic-paging.patch` + `server/vram_ledger.go`):**
  - On VMM-capable CUDA and ROCm GPUs, `llama_kv_cache` and `llama_memory_recurrent` reserve virtual address space up front (`0 B` physical VRAM) and demand-map `2 MiB`-aligned physical HBM2/GDDR slabs as lowest-page-first 16-token Radix blocks grow, unmapping cold slabs via `POST /internal/vram/trim` after Host-RAM L2 flush.
  - Multimodal projectors default to **thread-safe lazy loading** (`OLLAMA_LAZY_MMPROJ=true` / `--mmproj-lazy`), saving ~1+ GiB of VRAM on text-only turns until a request containing media arrives, and reclaiming `mmproj` when idle under VRAM pressure.
  - Read-only GPU model weights allocate inside VMM virtual ranges backed by persistent Host-RAM GGUF `mmap` / repack intervals. Before ever terminating an idle runner (Tier 4), the Go **5-Tier GPU Page Table** reclaims unpinned KV slabs (Tier 1), idle `mmproj`/recurrent slots (Tier 2), and **partial tail weight slabs of idle runners** (`POST /internal/vram/park`, Tier 3 — `0 B` PCIe write on eviction, fast partial H2D wake, while Tier 0 active runners are un-evictable).
- **Two-Stage Admission + Exact C++ `--fit gpu-only` Right-Sizing (`006-gpu-only-exact-fit.patch`):**
  - First, the Go scheduler runs a fast pre-flight placement and 5-tier reclamation pass (trimming/parking idle slabs before evicting runners, or failing fast with HTTP `503` / `507` if minimum requirements exceed usable VRAM).
  - Second, inside `llama-server`, `--fit gpu-only` (`--fit-target 256`, `--fit-ctx`, `--fit-min-slots`) constructs real `no_alloc = true` `ggml` graphs after HIP/CUDA + `rocBLAS`/`cuBLAS` context initialization to right-size optional recurrent parallel slots and unified paged KV tokens onto exact 16-token boundaries while **strictly forbidding CPU layer spill**.
- **Authoritative JSON VRAM Telemetry & `ollama ps` Physical Residency (`GET /internal/vram/status`):**
  - Synchronizes per-device model/context/compute bytes, fitted `n_ctx` & `n_slots`, layer offload counts, and VMM virtual/mapped/parked breakdowns directly from structured `llama-server` JSON rather than stderr log scraping (gating `--log-verbosity 4` behind `OLLAMA_DEBUG`) and preserves full `-b 2048 -ub 2048` generation batch sizes on VMM-capable discrete GPUs.
  - Reports physical `Size == SizeVRAM` for 100%-GPU VMM models so `ollama ps` displays `100% GPU` (or `100% GPU (512 MiB parked)`) instead of a false CPU/GPU split when virtual KV/RS or lazy `mmproj` slabs are unmapped, while `/api/ps` exposes `vram_virtual_bytes`, `vram_parked_bytes`, and `vram_reclaimable_bytes`.

### 2. Elastic Multi-GPU Replica Scheduler, Work-Conserving Batch-Affinity & Aging
- **Dynamic `1 -> N` Replica Scaling (`OLLAMA_MAX_REPLICAS_PER_MODEL`):** Automatically spawns additional single-GPU or multi-GPU model replicas across idle GPUs when concurrent requests arrive, tracked with per-GPU atomic VRAM reservations.
- **Transfer-vs-Recompute Cost & Prefix-Locality Routing:** Scores candidate replicas using live-measured PCIe H2D bandwidth (`VRAMUnparkResponse` EWMA) and dynamic per-runner `kvBytesPerToken` across weight-unpark DMA cost + `min(recompute_time, host_l2_dma_time)` (restoring prefixes $\ge 128$ tokens from Host-RAM L2 over PCIe while recomputing tiny $< 128$-token prefixes directly) + active queue depth, while preventing non-idle batch dispatch onto parked replicas.
- **Work-Conserving Batch-Affinity + $4 \times T_{\text{wake}}$ Anti-Thrash Quantum + Starvation-Free Aging:** Drains queued requests for hot unparked GPU models first to maximize throughput without requiring manual priority headers, enforces a minimum residency quantum ($4 \times T_{\text{wake}}$) after weight wakeups, and promotes waiting models once their oldest request crosses `OLLAMA_SCHED_AGING_MS` (default `20000` ms) so all requests complete without starvation. (`X-Ollama-Priority: high | normal | low` remains supported as an optional tie-breaker.)
- **Retry-Storm Superseding & Clean HTTP `499` Disconnects:** Canceled client requests return HTTP `499` instead of `500` and immediately cancel in-flight upstream generation without leaking streaming goroutines. Duplicate retries from the same TCP peer (`RemoteIP`) carrying explicit retry headers (`X-Stainless-Retry-Count`, `X-Retry-Count`, or `Idempotency-Key`) or replacing disconnected sockets supersede stale wait-queue entries without dropping genuine simultaneous parallel bursts.
- **Zero-Downtime Config Reload:** Reload scheduler parameters live via `SIGHUP` (re-reading `~/.ollama/server.json`) or localhost-only `GET /api/admin/config` and `POST /api/admin/config`:
  ```bash
  curl -s http://127.0.0.1:11434/api/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"gpu_only":true,"max_replicas_per_model":4,"kv_vram_budget":"0.85","split_mode":"auto","host_kv_cache_gb":32}'
  ```
- **Extended `/api/ps`, `GET /api/queue` & `ollama queue` Live Job Telemetry:** `/api/ps` reports per-replica `replica_id`, `gpus`, `in_flight`, `split_mode` (`single`, `tp`, `layer`, `cpu`), `kv_total_tokens`, `kv_used_tokens`, `kv_free_tokens`, `kv_utilization`, `radix_cached_tokens`, `radix_hit_tokens`, `l2_hit_tokens`, `l2_cached_bytes`, and `vram_parked_bytes`; `ollama queue` (`ollama queue -w` live watch, `ollama queue --json`, `ollama ps -q`, and `GET /api/queue`) displays per-GPU mapped/parked/free VRAM, Host-RAM L2 cache usage, active running/loading jobs (`ID`, `MODEL`, `REPLICA`, `CLIENT`, `ENDPOINT`, `PRI`, `PROMPT`, `WAIT`, `RUNNING`), and priority-ordered queued waiters (`POS`, `AGED`, `WAITING`, `REASON`).

### 3. 16-Token Block-Paged KV Cache, Zero-Copy LRU RadixAttention & KV Admission Queuing
- **Block-Paged Physical KV Pool (`OLLAMA_KV_VRAM_BUDGET`):** Replaces static `OLLAMA_NUM_PARALLEL * num_ctx` KV partitioning with a shared pool of 16-token physical KV pages sized from an explicit byte budget (e.g. `12GiB`) or free-VRAM fraction (e.g. `0.85`), accurately accounting for `f32`, `f16`, `bf16`, `f8_e4m3` (`fp8`), `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, hybrid `full_attention_interval` layers, and built-in MTP `f16` draft KV layers. Either a single maximum-context request or many concurrent shorter requests can dynamically consume up to 100% of the pool without runner restarts.
- **Cross-Vendor Paged `kv_rows` FlashAttention:** Unlocks indirect page-table (`KQV->src[5]`) FlashAttention across AMD ROCm/HIP (MFMA, WMMA, Vec, Tile), NVIDIA CUDA (Turing/Ampere/Hopper/Blackwell MMA, Vec, Tile), Apple Metal, and CPU — automatically probing backend capability at init and falling back cleanly to dense-mask unified attention when `--flash-attn off` or on backends without `kv_rows`.
- **Zero-Copy Reference-Counted LRU RadixAttention & Lazy Warm-Slot Retention:** Shares common system prompt, tool schema, RAG document, and multi-turn chat prefix pages zero-copy across concurrent sequences (`active_seq_refs`). Completed slots retain their warm KV/recurrent state in VRAM lazily until capacity is needed by incoming work or explicit `POST /internal/vram/trim` pressure, and warm slots automatically consult the global Radix/L2 tree (`llama_kv_radix_peek_match`) whenever a deeper cross-slot prefix exists. Synchronizes prefix state and prefill graph reservations across speculative decoding (`ctx_tgt` + `ctx_dft`) and inline Multi-Token Prediction (`--spec-type draft-mtp`), with 128K-token VMM FlashAttention graph reservation (`sched_reserve`) to prevent mid-conversation trunk reallocations.
- **Hybrid Causal + Recurrent Boundary & Coarse Prefill Checkpointing:** Attaches zero-copy (`std::shared_ptr`) recurrent state snapshots (`r_l` conv + `s_l` Gated DeltaNet / Mamba / SSM states) and MTP boundary states to block-aligned Radix nodes at prompt/turn boundaries plus periodic coarse prefill intervals (`LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT`, default `1024` tokens, `0` to disable) so interrupted, retried, or branching long-context requests resume from the nearest checkpoint boundary instead of recomputing from token 0.
- **Two-Layer KV-Budget Admission Control:** Enforces dispatch-time token reservation in the Go scheduler plus exact tokenized KV-page admission gating in `llama-server`. Concurrent bursts whose combined KV footprint exceeds `kv_total_tokens` wait cleanly in the admission queue with zero HTTP `500` errors, while a single request exceeding total runner context fails fast upfront with HTTP `400`.

### 4. True Multi-GPU Tensor Parallelism (`TP=N`, `OLLAMA_SPLIT_MODE`, `OLLAMA_TENSOR_SPLIT`)
- **Automatic Crossover & Asymmetric Multi-GPU Sharding (`OLLAMA_SPLIT_MODE=auto|tp|layer`, `OLLAMA_TENSOR_SPLIT`):** Automatically keeps small and embedding models below the interconnect crossover threshold `X` (`OLLAMA_TP_THRESHOLD_GB`) on the freest single GPU (avoiding PCIe sync barriers and extra per-GPU driver contexts while scaling out via independent data-parallel replicas under burst load), and shards heavy models `>= X` across GPUs via `--split-mode tensor` (`TP=N`). Supports manual proportional per-GPU split weights (`OLLAMA_TENSOR_SPLIT=2,1`, or automatic VRAM-proportional weights on mixed-size GPUs), automatically selecting asymmetric `TP` when attention KV heads divide cleanly into the weights and falling back to proportional `--split-mode layer` when indivisible.
- **NCCL / RCCL & Direct N-GPU P2P AllReduce:** Links NVIDIA NCCL (`GGML_CUDA_NCCL`) on CUDA builds and AMD RCCL (`GGML_HIP_RCCL`) on ROCm builds (automatically keeping FP32 reductions in `ncclFloat` on pre-BF16 architectures such as Volta/Turing, CDNA1, and RDNA1/RDNA2 to avoid software BF16 overhead), and includes a built-in `N`-GPU direct peer-to-peer (`cudaMemcpyAsync` / `hipMemcpyPeerAsync` + event sync) AllReduce fallback with zero host-RAM bounce when NCCL/RCCL is not installed.

### 5. Bounded Host-RAM L2 KV-Cache & Recurrent Checkpoint Offloading (`OLLAMA_HOST_KV_CACHE_GB`)
- **Asynchronous Tier-2 Prefix Cache:** Streams committed 16-token KV pages and hybrid recurrent/MTP checkpoints asynchronously in the background to a bounded Host-RAM LRU store (`/dev/shm` tmpfs on Linux when sufficient free space exists, automatically falling back to `OLLAMA_HOST_KV_CACHE_DIR` or `$TMPDIR`/`/tmp` inside small 64 MiB container mounts and on macOS/Windows) with zero mid-prefill D2H/disk stalls.
- **Cross-Eviction & Cross-Replica Batched DMA Restore:** Survives full GPU model unloads and shares prefix blocks across independent GPU replicas, restoring cold misses via batched contiguous H2D transfers through a pinned host staging buffer.
- **Strict 5-Tuple Cache Key Isolation:** Every L2 block is keyed and header-verified by `(model_digest, kv_quant_type [including v_trans & rotation], tp_rank, tp_world_size, prefix_block_hash)` with FNV-1a payload checksums so incompatible models, KV quantizations, layouts, or TP topologies are never restored.

### 6. AMD Instinct MI100 (`gfx908` / CDNA1) ROCm 10.2 Port, HIP VMM & Standalone `.deb` Packager
- **Isolated `002-gfx908-mi100.patch`:** Restores & optimizes `gfx908` across ROCm 6.2 through ROCm 10.2 (`stable.repo.amd.com` official restored `gfx908` packages), including Wave64 DPP reductions, 32-row MFMA FlashAttention tiles (`head_dim <= 512` and `M=2..5` MTP verification threshold tuning), vectorized block dequantizers (`Q4_K`/`Q5_K`/`Q6_K`/`Q4_0`/`Q8_0`/`IQ4_NL`/`IQ4_XS`), 2-row MMVQ kernels, fused `IQ4_NL` gate+up+SwiGLU, and in-process rocBLAS Tensile GEMM autotuning (`GGML_HIP_GEMM_AUTOTUNE_GFX908`).
- **HIP Virtual Memory Management (`GGML_HIP_NO_VMM=OFF`) with Multi-GPU Runtime Safety Guard:** Activates `ggml_cuda_pool_vmm` on-demand virtual memory pooling on discrete CDNA (`gfx908`, `gfx90a`, `gfx942`, `gfx950`) and discrete RDNA1–3 GPUs to eliminate multi-buffer `ggml_cuda_pool_leg` scratch fragmentation and reduce default GPU-only fit headroom to `256 MiB`, while **automatically falling back to `ggml_cuda_pool_leg` at runtime** on RDNA4 (`gfx12*`, avoiding `llama.cpp #32350` nonzero-offset `hipMemSetAccess` failures) and AMD APUs (`prop.integrated != 0`, preserving unified GTT memory) — with `GGML_HIP_VMM=0|1` available as an explicit runtime override.
- **Modular Self-Contained Debian Packages (`scripts/build-deb.sh` & `.github/workflows/apt-repo.yml`):** Builds sub-95 MB `.deb` packages in `./dist-deb/` (`ollama` core CLI/daemon + multi-ISA CPU `llama-server`, plus ROCm 10.2 `ollama-rocm-hip`, `ollama-rocm-blas`, `ollama-rocm-rccl`, and `ollama-rocm-comgr` bundling `libamdhip64.so.7`, portable `rocm_sysdeps` libraries, and `.kpack` device archives) linked against a `GLIBC 2.34` compatibility shim for Debian 12/13 and Ubuntu 22.04/24.04, and publishes a SHA-512 GPG-signed APT repository to the `gh-pages` branch on `v*` tags.

### Fork Configuration Reference

| Variable / Header / Endpoint | Default | Description |
|---|---|---|
| `OLLAMA_GPU_ONLY` | `true` | Require 100% GPU VRAM fit via exact C++ `--fit gpu-only`; refuse CPU layer spill or CPU fallback (`503`/`507`). Set `false` to opt out. |
| `OLLAMA_LAZY_MMPROJ` | `true` | Defer loading multimodal `mmproj` weights until the first request containing media (`--mmproj-lazy`), reclaiming when idle under VRAM pressure. |
| `OLLAMA_SCHED_AGING_MS` | `20000` | Bounded anti-starvation aging deadline (ms) before queued requests for unloaded/parked models promote ahead of resident work. |
| `LLAMA_ARG_FIT_TARGET` | `256` (when `OLLAMA_GPU_ONLY=true`) | Per-device free-VRAM safety margin in MiB preserved by `llama-server --fit`. |
| `GGML_HIP_VMM` | auto (`1` discrete CDNA/RDNA1–3, `0` RDNA4/APU) | Runtime override (`0` or `1`) for HIP Virtual Memory Management (`ggml_cuda_pool_vmm`). |
| `OLLAMA_KV_CACHE_TYPE` | auto (GGUF precision match) | When unset with FlashAttention active, uses `f16` for 16/32-bit models and `q8_0` for `<= 8-bit` quantized models; set explicitly (`f16`, `q8_0`, `q4_0`) to override. |
| `OLLAMA_CONTEXT_LENGTH` | auto (`n_ctx_train` on VMM GPUs) | Virtual context cap; when unset on VMM GPUs, expands automatically up to the model's `n_ctx_train` bounded by total GPU VRAM while mapping `2 MiB` physical slabs on demand. |
| `OLLAMA_NUM_PARALLEL` | auto (up to `256` on VMM GPUs) | Virtual parallel slot cap; when unset on VMM GPUs, scales up to `256` slots (`LLAMA_MAX_SEQ`) gated dynamically at runtime by live physical GPU VRAM headroom. |
| `OLLAMA_MAX_LOADED_MODELS` | `0` (uncapped on VMM GPUs) | Co-resident model limit; uncapped by count on VMM GPUs (bounded dynamically by 5-tier physical VRAM reclamation). |
| `OLLAMA_MAX_REPLICAS_PER_MODEL` | `0` (auto) | Maximum elastic GPU replicas per loaded model across disjoint GPUs. |
| `OLLAMA_KV_VRAM_BUDGET` | `""` (auto) | Per-runner GPU KV pool budget as explicit size (`12GiB`, `8192MiB`) or free-VRAM fraction (`0.85`). |
| `OLLAMA_SPLIT_MODE` | `auto` | Multi-GPU execution mode: `auto` (single-GPU `< X`, prefer `TP` `>= X`, fallback `layer`), `tp`, or `layer`. |
| `OLLAMA_TENSOR_SPLIT` | `""` (auto equal / VRAM-proportional) | Optional comma-separated per-GPU split weights (e.g. `2,1` or `3,1`) for heterogeneous GPUs. |
| `OLLAMA_TP_THRESHOLD_GB` | auto (from layer count & interconnect) | Optional model weight threshold override (GiB) above which `OLLAMA_SPLIT_MODE=auto` shards across multiple GPUs. |
| `OLLAMA_HOST_KV_CACHE_GB` | `0` (disabled) | Bounded Host-RAM L2 KV & recurrent checkpoint cache budget in GiB (e.g. `32`; demand-allocated per `.l2kv` block with LRU eviction). |
| `OLLAMA_HOST_KV_CACHE_DIR` | auto (`/dev/shm` or `$TMPDIR`) | Optional directory override for Host-RAM L2 block files. |
| `LLAMA_KV_MAX_CKPT_MB` | auto (~10% host RAM, <=4 ckpts) | Optional override (MiB) for in-RAM Radix hybrid recurrent checkpoint budget. |
| `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT` | `1024` | Coarse token spacing (min `512`, `0` disables mid-prefill checkpoints) for periodic Radix recurrent/MTP prefill snapshots. |
| `OLLAMA_DEBUG` | `false` | Enable debug logging and verbose `llama-server --log-verbosity 4` trace output. |
| `X-Ollama-Priority` (HTTP header) | `normal` | Request scheduling priority on `/api/chat` & `/api/generate`: `high`, `normal`, or `low`. |
| `Idempotency-Key` / `X-Stainless-Retry-Count` / `X-Retry-Count` | optional | Explicit retry headers used with `RemoteIP` + payload digest to supersede stale queued retry attempts. |
| `GET /api/queue` / `ollama queue` (`-w`, `--json`) | all API clients | Inspect live per-GPU VMM headroom, running/loading inference jobs, and priority-ordered queued jobs with wait reasons. |
| `GET` / `POST /api/admin/config` | localhost only | Inspect or hot-update `gpu_only`, `max_replicas_per_model`, `kv_vram_budget`, `split_mode`, `tensor_split`, `tp_threshold_gb`, `host_kv_cache_gb`, `aging_deadline_ms`. |

---

## Download

### macOS

```shell
curl -fsSL https://ollama.com/install.sh | sh
```

or [download manually](https://ollama.com/download/Ollama.dmg)

### Windows

```shell
irm https://ollama.com/install.ps1 | iex
```

or [download manually](https://ollama.com/download/OllamaSetup.exe)

### Linux

```shell
curl -fsSL https://ollama.com/install.sh | sh
```

[Manual install instructions](https://docs.ollama.com/linux#manual-install)

### APT Installation (Debian 12/13 & Ubuntu 22.04/24.04 Proxmox LXCs)

This fork hosts a cryptographically signed APT repository on GitHub Pages (`https://gcoffland.github.io/ollama/`) containing self-contained `amd64` `.deb` packages (`libc6 >= 2.34`, no compilers, Go, or external ROCm SDK installation required on target LXCs):

```shell
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://gcoffland.github.io/ollama/pubkey.gpg -o /etc/apt/keyrings/ollama.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/ollama.gpg] https://gcoffland.github.io/ollama/ ./" | sudo tee /etc/apt/sources.list.d/ollama.list >/dev/null
sudo apt-get update && sudo apt-get install -y ollama
```

- **Prebuilt APT target hardware:** The hosted GitHub Pages APT repository provides precompiled `amd64` packages for **all x86_64 CPUs** (14 ISA variants) + **AMD Instinct MI100 (`gfx908`) ROCm** (`libc6 >= 2.34`). NVIDIA CUDA, newer AMD ROCm architectures (`./scripts/build-deb.sh --build --arch <gfxXXXX>`), Vulkan, and Apple Metal remain fully supported when building from source.
- **ROCm GPU LXCs (default):** `apt-get install -y ollama` installs `ollama` plus its recommended `ollama-rocm-hip`, `ollama-rocm-blas`, `ollama-rocm-rccl`, and `ollama-rocm-comgr` runtime packages.
- **CPU-only LXCs:** Use `sudo apt-get install -y --no-install-recommends ollama` to install only the core 22 MB `ollama` + multi-ISA CPU `llama-server` package.
- **First-install service activation:** Review `/etc/ollama/ollama.env` (protected in `DEBIAN/conffiles` across `apt upgrade`), replace `OLLAMA_INITIAL_SETUP=CHANGE_ME` with `ready`, and start the hardened systemd service:
  ```shell
  sudo editor /etc/ollama/ollama.env
  sudo systemctl start ollama.service
  ```

### Docker

The official [Ollama Docker image](https://hub.docker.com/r/ollama/ollama) `ollama/ollama` is available on Docker Hub.

### Libraries

- [ollama-python](https://github.com/ollama/ollama-python)
- [ollama-js](https://github.com/ollama/ollama-js)

### Community

- [Discord](https://discord.gg/ollama)
- [𝕏 (Twitter)](https://x.com/ollama)
- [Reddit](https://reddit.com/r/ollama)

## Get started

```
ollama
```

You'll be prompted to run a model or connect Ollama to your existing agents or applications such as `Claude Code`, `OpenClaw`, `OpenCode` , `Codex`, `Copilot`,  and more.

### Coding

To launch a specific integration:

```
ollama launch claude
```

Supported integrations include [Claude Code](https://docs.ollama.com/integrations/claude-code), [Codex](https://docs.ollama.com/integrations/codex), [Copilot CLI](https://docs.ollama.com/integrations/copilot-cli), [DeepSeek Harness](https://docs.ollama.com/integrations/deepseek-harness), [Droid](https://docs.ollama.com/integrations/droid), and [OpenCode](https://docs.ollama.com/integrations/opencode).

### AI assistant

Use [OpenClaw](https://docs.ollama.com/integrations/openclaw) to turn Ollama into a personal AI assistant across WhatsApp, Telegram, Slack, Discord, and more:

```
ollama launch openclaw
```

### Chat with a model

Run and chat with [Gemma 4](https://ollama.com/library/gemma4):

```
ollama run gemma4
```

See [ollama.com/library](https://ollama.com/library) for the full list.

See the [quickstart guide](https://docs.ollama.com/quickstart) for more details.

## REST API

Ollama has a REST API for running and managing models.

```
curl http://localhost:11434/api/chat -d '{
  "model": "gemma4",
  "messages": [{
    "role": "user",
    "content": "Why is the sky blue?"
  }],
  "stream": false
}'
```

See the [API documentation](https://docs.ollama.com/api) for all endpoints.

### Python

```
pip install ollama
```

```python
from ollama import chat

response = chat(model='gemma4', messages=[
  {
    'role': 'user',
    'content': 'Why is the sky blue?',
  },
])
print(response.message.content)
```

### JavaScript

```
npm i ollama
```

```javascript
import ollama from "ollama";

const response = await ollama.chat({
  model: "gemma4",
  messages: [{ role: "user", content: "Why is the sky blue?" }],
});
console.log(response.message.content);
```

## Supported backends

- [llama.cpp](https://github.com/ggml-org/llama.cpp) project founded by Georgi Gerganov.

## Documentation

- [CLI reference](https://docs.ollama.com/cli)
- [REST API reference](https://docs.ollama.com/api)
- [Importing models](https://docs.ollama.com/import)
- [Modelfile reference](https://docs.ollama.com/modelfile)
- [Building from source](https://github.com/ollama/ollama/blob/main/docs/development.md)

## Community Integrations

> Want to add your project? Open a pull request.

### Chat Interfaces

#### Web

- [Open WebUI](https://github.com/open-webui/open-webui) - Extensible, self-hosted AI interface
- [Onyx](https://github.com/onyx-dot-app/onyx) - Connected AI workspace
- [LibreChat](https://github.com/danny-avila/LibreChat) - Enhanced ChatGPT clone with multi-provider support
- [Lobe Chat](https://github.com/lobehub/lobe-chat) - Modern chat framework with plugin ecosystem ([docs](https://lobehub.com/docs/self-hosting/examples/ollama))
- [NextChat](https://github.com/ChatGPTNextWeb/ChatGPT-Next-Web) - Cross-platform ChatGPT UI ([docs](https://docs.nextchat.dev/models/ollama))
- [Perplexica](https://github.com/ItzCrazyKns/Perplexica) - AI-powered search engine, open-source Perplexity alternative
- [big-AGI](https://github.com/enricoros/big-AGI) - AI suite for professionals
- [Lollms WebUI](https://github.com/ParisNeo/lollms-webui) - Multi-model web interface
- [ChatOllama](https://github.com/sugarforever/chat-ollama) - Chatbot with knowledge bases
- [Bionic GPT](https://github.com/bionic-gpt/bionic-gpt) - On-premise AI platform
- [Chatbot UI](https://github.com/ivanfioravanti/chatbot-ollama) - ChatGPT-style web interface
- [Hollama](https://github.com/fmaclen/hollama) - Minimal web interface
- [Chatbox](https://github.com/Bin-Huang/Chatbox) - Desktop and web AI client
- [chat](https://github.com/swuecho/chat) - Chat web app for teams
- [Ollama RAG Chatbot](https://github.com/datvodinh/rag-chatbot.git) - Chat with multiple PDFs using RAG
- [Tkinter-based client](https://github.com/chyok/ollama-gui) - Python desktop client

#### Desktop

- [Dify.AI](https://github.com/langgenius/dify) - LLM app development platform
- [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) - All-in-one AI app for Mac, Windows, and Linux
- [Maid](https://github.com/Mobile-Artificial-Intelligence/maid) - Cross-platform mobile and desktop client
- [Witsy](https://github.com/nbonamy/witsy) - AI desktop app for Mac, Windows, and Linux
- [Cherry Studio](https://github.com/kangfenmao/cherry-studio) - Multi-provider desktop client
- [Ollama App](https://github.com/JHubi1/ollama-app) - Multi-platform client for desktop and mobile
- [PyGPT](https://github.com/szczyglis-dev/py-gpt) - AI desktop assistant for Linux, Windows, and Mac
- [Alpaca](https://github.com/Jeffser/Alpaca) - GTK4 client for Linux and macOS
- [SwiftChat](https://github.com/aws-samples/swift-chat) - Cross-platform including iOS, Android, and Apple Vision Pro
- [Enchanted](https://github.com/AugustDev/enchanted) - Native macOS and iOS client
- [RWKV-Runner](https://github.com/josStorer/RWKV-Runner) - Multi-model desktop runner
- [Ollama Grid Search](https://github.com/dezoito/ollama-grid-search) - Evaluate and compare models
- [macai](https://github.com/Renset/macai) - macOS client for Ollama and ChatGPT
- [AI Studio](https://github.com/MindWorkAI/AI-Studio) - Multi-provider desktop IDE
- [Reins](https://github.com/ibrahimcetin/reins) - Parameter tuning and reasoning model support
- [ConfiChat](https://github.com/1runeberg/confichat) - Privacy-focused with optional encryption
- [LLocal.in](https://github.com/kartikm7/llocal) - Electron desktop client
- [MindMac](https://mindmac.app) - AI chat client for Mac
- [Msty](https://msty.app) - Multi-model desktop client
- [BoltAI for Mac](https://boltai.com) - AI chat client for Mac
- [IntelliBar](https://intellibar.app/) - AI-powered assistant for macOS
- [Kerlig AI](https://www.kerlig.com/) - AI writing assistant for macOS
- [Hillnote](https://hillnote.com) - Markdown-first AI workspace
- [Perfect Memory AI](https://www.perfectmemory.ai/) - Productivity AI personalized by screen and meeting history

#### Mobile

- [Ollama Android Chat](https://github.com/sunshine0523/OllamaServer) - One-click Ollama on Android
- [Quock](https://github.com/matteocelani/quock) - Native iOS client for Ollama Cloud

> SwiftChat, Enchanted, Maid, Ollama App, Reins, and ConfiChat listed above also support mobile platforms.

### Code Editors & Development

- [Cline](https://github.com/cline/cline) - VS Code extension for multi-file/whole-repo coding
- [Continue](https://github.com/continuedev/continue) - Open-source AI code assistant for any IDE
- [Void](https://github.com/voideditor/void) - Open source AI code editor, Cursor alternative
- [Copilot for Obsidian](https://github.com/logancyang/obsidian-copilot) - AI assistant for Obsidian
- [twinny](https://github.com/rjmacarthy/twinny) - Copilot and Copilot chat alternative
- [gptel Emacs client](https://github.com/karthink/gptel) - LLM client for Emacs
- [Ollama Copilot](https://github.com/bernardo-bruning/ollama-copilot) - Use Ollama as GitHub Copilot
- [Obsidian Local GPT](https://github.com/pfrankov/obsidian-local-gpt) - Local AI for Obsidian
- [Ellama Emacs client](https://github.com/s-kostyaev/ellama) - LLM tool for Emacs
- [orbiton](https://github.com/xyproto/orbiton) - Config-free text editor with Ollama tab completion
- [AI ST Completion](https://github.com/yaroslavyaroslav/OpenAI-sublime-text) - Sublime Text 4 AI assistant
- [VT Code](https://github.com/vinhnx/vtcode) - Rust-based terminal coding agent with Tree-sitter
- [QodeAssist](https://github.com/Palm1r/QodeAssist) - AI coding assistant for Qt Creator
- [AI Toolkit for VS Code](https://aka.ms/ai-tooklit/ollama-docs) - Microsoft-official VS Code extension
- [Open Interpreter](https://docs.openinterpreter.com/language-model-setup/local-models/ollama) - Natural language interface for computers
- [oxi](https://github.com/maziluiosif/oxi) - Native Rust desktop coding agent with editor, Git panel and terminal

### Libraries & SDKs

- [LiteLLM](https://github.com/BerriAI/litellm) - Unified API for 100+ LLM providers
- [Semantic Kernel](https://github.com/microsoft/semantic-kernel/tree/main/python/semantic_kernel/connectors/ai/ollama) - Microsoft AI orchestration SDK
- [LangChain4j](https://github.com/langchain4j/langchain4j) - Java LangChain ([example](https://github.com/langchain4j/langchain4j-examples/tree/main/ollama-examples/src/main/java))
- [LangChainGo](https://github.com/tmc/langchaingo/) - Go LangChain ([example](https://github.com/tmc/langchaingo/tree/main/examples/ollama-completion-example))
- [Spring AI](https://github.com/spring-projects/spring-ai) - Spring framework AI support ([docs](https://docs.spring.io/spring-ai/reference/api/chat/ollama-chat.html))
- [LangChain](https://python.langchain.com/docs/integrations/chat/ollama/) and [LangChain.js](https://js.langchain.com/docs/integrations/chat/ollama/) with [example](https://js.langchain.com/docs/tutorials/local_rag/)
- [Ollama for Ruby](https://github.com/crmne/ruby_llm) - Ruby LLM library
- [any-llm](https://github.com/mozilla-ai/any-llm) - Unified LLM interface by Mozilla
- [OllamaSharp for .NET](https://github.com/awaescher/OllamaSharp) - .NET SDK
- [LangChainRust](https://github.com/Abraxas-365/langchain-rust) - Rust LangChain ([example](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_ollama.rs))
- [Agents-Flex for Java](https://github.com/agents-flex/agents-flex) - Java agent framework ([example](https://github.com/agents-flex/agents-flex/tree/main/agents-flex-chat/agents-flex-chat-ollama))
- [Elixir LangChain](https://github.com/brainlid/langchain) - Elixir LangChain
- [Ollama-rs for Rust](https://github.com/pepperoni21/ollama-rs) - Rust SDK
- [LangChain for .NET](https://github.com/tryAGI/LangChain) - .NET LangChain ([example](https://github.com/tryAGI/LangChain/blob/main/examples/LangChain.Samples.OpenAI/Program.cs))
- [chromem-go](https://github.com/philippgille/chromem-go) - Go vector database with Ollama embeddings ([example](https://github.com/philippgille/chromem-go/tree/v0.5.0/examples/rag-wikipedia-ollama))
- [LangChainDart](https://github.com/davidmigloz/langchain_dart) - Dart LangChain
- [LlmTornado](https://github.com/lofcz/llmtornado) - Unified C# interface for multiple inference APIs
- [Ollama4j for Java](https://github.com/ollama4j/ollama4j) - Java SDK
- [Ollama for Laravel](https://github.com/cloudstudio/ollama-laravel) - Laravel integration
- [Ollama for Swift](https://github.com/mattt/ollama-swift) - Swift SDK
- [LlamaIndex](https://docs.llamaindex.ai/en/stable/examples/llm/ollama/) and [LlamaIndexTS](https://developers.llamaindex.ai/typescript/framework/modules/models/llms/ollama/) - Data framework for LLM apps
- [Haystack](https://github.com/deepset-ai/haystack-integrations/blob/main/integrations/ollama.md) - AI pipeline framework
- [Firebase Genkit](https://firebase.google.com/docs/genkit/plugins/ollama) - Google AI framework
- [Ollama-hpp for C++](https://github.com/jmont-dev/ollama-hpp) - C++ SDK
- [PromptingTools.jl](https://github.com/svilupp/PromptingTools.jl) - Julia LLM toolkit ([example](https://svilupp.github.io/PromptingTools.jl/dev/examples/working_with_ollama))
- [Ollama for R - rollama](https://github.com/JBGruber/rollama) - R SDK
- [Portkey](https://portkey.ai/docs/welcome/integration-guides/ollama) - AI gateway
- [Testcontainers](https://testcontainers.com/modules/ollama/) - Container-based testing
- [LLPhant](https://github.com/theodo-group/LLPhant?tab=readme-ov-file#ollama) - PHP AI framework

### Frameworks & Agents

- [AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/blob/master/docs/platform/ollama.md) - Autonomous AI agent platform
- [crewAI](https://github.com/crewAIInc/crewAI) - Multi-agent orchestration framework
- [Strands Agents](https://github.com/strands-agents/sdk-python) - Model-driven agent building by AWS
- [Cheshire Cat](https://github.com/cheshire-cat-ai/core) - AI assistant framework
- [any-agent](https://github.com/mozilla-ai/any-agent) - Unified agent framework interface by Mozilla
- [Stakpak](https://github.com/stakpak/agent) - Open source DevOps agent
- [Hexabot](https://github.com/hexastack/hexabot) - Conversational AI builder
- [Neuro SAN](https://github.com/cognizant-ai-lab/neuro-san-studio) - Multi-agent orchestration ([docs](https://github.com/cognizant-ai-lab/neuro-san-studio/blob/main/docs/user_guide.md#ollama))

### RAG & Knowledge Bases

- [RAGFlow](https://github.com/infiniflow/ragflow) - RAG engine based on deep document understanding
- [R2R](https://github.com/SciPhi-AI/R2R) - Open-source RAG engine
- [MaxKB](https://github.com/1Panel-dev/MaxKB/) - Ready-to-use RAG chatbot
- [Minima](https://github.com/dmayboroda/minima) - On-premises or fully local RAG
- [Chipper](https://github.com/TilmanGriesel/chipper) - AI interface with Haystack RAG
- [ARGO](https://github.com/xark-argo/argo) - RAG and deep research on Mac/Windows/Linux
- [Archyve](https://github.com/nickthecook/archyve) - RAG-enabling document library
- [Casibase](https://casibase.org) - AI knowledge base with RAG and SSO
- [BrainSoup](https://www.nurgo-software.com/products/brainsoup) - Native client with RAG and multi-agent automation

### Bots & Messaging

- [LangBot](https://github.com/RockChinQ/LangBot) - Multi-platform messaging bots with agents and RAG
- [AstrBot](https://github.com/AstrBotDevs/AstrBot/) - Multi-platform chatbot with RAG and plugins
- [Discord-Ollama Chat Bot](https://github.com/kevinthedang/discord-ollama) - TypeScript Discord bot
- [Ollama Telegram Bot](https://github.com/ruecat/ollama-telegram) - Telegram bot
- [LLM Telegram Bot](https://github.com/innightwolfsleep/llm_telegram_bot) - Telegram bot for roleplay

### Terminal & CLI

- [aichat](https://github.com/sigoden/aichat) - All-in-one LLM CLI with Shell Assistant, RAG, and AI tools
- [oterm](https://github.com/ggozad/oterm) - Terminal client for Ollama
- [gollama](https://github.com/sammcj/gollama) - Go-based model manager for Ollama
- [tlm](https://github.com/yusufcanb/tlm) - Local shell copilot
- [tenere](https://github.com/pythops/tenere) - TUI for LLMs
- [ParLlama](https://github.com/paulrobello/parllama) - TUI for Ollama
- [llm-ollama](https://github.com/taketwo/llm-ollama) - Plugin for [Datasette's LLM CLI](https://llm.datasette.io/en/stable/)
- [ShellOracle](https://github.com/djcopley/ShellOracle) - Shell command suggestions
- [LLM-X](https://github.com/mrdjohnson/llm-x) - Progressive web app for LLMs
- [cmdh](https://github.com/pgibler/cmdh) - Natural language to shell commands
- [VT](https://github.com/vinhnx/vt.ai) - Minimal multimodal AI chat app

### Productivity & Apps

- [AppFlowy](https://github.com/AppFlowy-IO/AppFlowy) - AI collaborative workspace, self-hostable Notion alternative
- [Screenpipe](https://github.com/mediar-ai/screenpipe) - 24/7 screen and mic recording with AI-powered search
- [Vibe](https://github.com/thewh1teagle/vibe) - Transcribe and analyze meetings
- [Page Assist](https://github.com/n4ze3m/page-assist) - Chrome extension for AI-powered browsing
- [NativeMind](https://github.com/NativeMindBrowser/NativeMindExtension) - Private, on-device browser AI assistant
- [Ollama Fortress](https://github.com/ParisNeo/ollama_proxy_server) - Security proxy for Ollama
- [1Panel](https://github.com/1Panel-dev/1Panel/) - Web-based Linux server management
- [Writeopia](https://github.com/Writeopia/Writeopia) - Text editor with Ollama integration
- [QA-Pilot](https://github.com/reid41/QA-Pilot) - GitHub code repository understanding
- [Raycast extension](https://github.com/MassimilianoPasquini97/raycast_ollama) - Ollama in Raycast
- [Painting Droid](https://github.com/mateuszmigas/painting-droid) - Painting app with AI integrations
- [Serene Pub](https://github.com/doolijb/serene-pub) - AI roleplaying app
- [Mayan EDMS](https://gitlab.com/mayan-edms/mayan-edms) - Document management with Ollama workflows
- [TagSpaces](https://www.tagspaces.org) - File management with [AI tagging](https://docs.tagspaces.org/ai/)

### Observability & Monitoring

- [Opik](https://www.comet.com/docs/opik/cookbook/ollama) - Debug, evaluate, and monitor LLM applications
- [OpenLIT](https://github.com/openlit/openlit) - OpenTelemetry-native monitoring for Ollama and GPUs
- [Lunary](https://lunary.ai/docs/integrations/ollama) - LLM observability with analytics and PII masking
- [Langfuse](https://langfuse.com/docs/integrations/ollama) - Open source LLM observability
- [HoneyHive](https://docs.honeyhive.ai/integrations/ollama) - AI observability and evaluation for agents
- [MLflow Tracing](https://mlflow.org/docs/latest/llms/tracing/index.html#automatic-tracing) - Open source LLM observability

### Database & Embeddings

- [pgai](https://github.com/timescale/pgai) - PostgreSQL as a vector database ([guide](https://github.com/timescale/pgai/blob/main/docs/vectorizer-quick-start.md))
- [MindsDB](https://docs.mindsdb.com/integrations/ai-engines/ollama) - Connect Ollama with 200+ data platforms
- [chromem-go](https://github.com/philippgille/chromem-go/blob/v0.5.0/embed_ollama.go) - Embeddable vector database for Go ([example](https://github.com/philippgille/chromem-go/tree/v0.5.0/examples/rag-wikipedia-ollama))
- [Kangaroo](https://github.com/dbkangaroo/kangaroo) - AI-powered SQL client

### Infrastructure & Deployment

#### Cloud

- [Google Cloud](https://cloud.google.com/run/docs/tutorials/gpu-gemma2-with-ollama)
- [Fly.io](https://fly.io/docs/python/do-more/add-ollama/)
- [Koyeb](https://www.koyeb.com/deploy/ollama)
- [Harbor](https://github.com/av/harbor) - Containerized LLM toolkit with Ollama as default backend

#### Package Managers

- [Pacman](https://archlinux.org/packages/extra/x86_64/ollama/)
- [Homebrew](https://formulae.brew.sh/formula/ollama)
- [Nix package](https://search.nixos.org/packages?show=ollama&from=0&size=50&sort=relevance&type=packages&query=ollama)
- [Helm Chart](https://artifacthub.io/packages/helm/ollama-helm/ollama)
- [Gentoo](https://github.com/gentoo/gentoo/tree/master/sci-ml/ollama)
- [Flox](https://flox.dev/blog/ollama-part-one)
- [Guix channel](https://codeberg.org/tusharhero/ollama-guix)
