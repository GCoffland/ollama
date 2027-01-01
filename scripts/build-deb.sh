#!/usr/bin/env bash
# ==============================================================================
# Build and package Ollama as self-contained Debian (.deb) archives (< 95 MB
# each for GitHub Pages APT hosting) targeting Debian 12/13 & Ubuntu 22.04/24.04.
#
# Usage:
#   ./scripts/build-deb.sh [options]
#
# Options:
#   --build                 Compile C++/GPU backends and Go binary before packaging
#   --clean-build           Remove ./build and compile cleanly from scratch
#   --backend <mode>        auto (default), rocm, or cpu
#   --version <ver>         Override package upstream version (default: git tag)
#   --pkg-rel <rel>         Debian package revision (default: 1)
#   --arch <hip_arch>       Target ROCm GPU architecture (default: gfx908)
#   --rocm-path <path>      ROCm SDK/runtime root (default: /opt/rocm)
#   --no-bundle-rocm        Skip companion ollama-rocm-* runtime .deb packages
#   --out-dir <dir>         Output directory for .deb files (default: ./dist-deb)
#   --jobs <N>              Parallel build jobs (default: nproc)
#   -h, --help              Show help
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
STAGE_BASE="${REPO_ROOT}/build-tmp/deb-staging"
OUT_DIR="${REPO_ROOT}/dist-deb"

DO_BUILD=0
CLEAN_BUILD=0
BACKEND_MODE="${OLLAMA_DEB_BACKEND:-auto}"
BUNDLE_ROCM=1
HIP_ARCH="${HIP_ARCH:-gfx908}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
JOBS="$(nproc)"
JOBS_SET=0
PKG_VERSION=""
DEB_REVISION="${DEB_REVISION:-1}"
DEB_MAINTAINER="${DEB_MAINTAINER:-GCoffland <GCoffland@users.noreply.github.com>}"
MAX_DEB_BYTES=$((95 * 1024 * 1024))

usage() {
    sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)          DO_BUILD=1; shift ;;
        --clean-build)    DO_BUILD=1; CLEAN_BUILD=1; shift ;;
        --backend)        BACKEND_MODE="$2"; shift 2 ;;
        --version)        PKG_VERSION="$2"; shift 2 ;;
        --pkg-rel)        DEB_REVISION="$2"; shift 2 ;;
        --arch)           HIP_ARCH="$2"; shift 2 ;;
        --rocm-path)      ROCM_PATH="$2"; shift 2 ;;
        --no-bundle-rocm) BUNDLE_ROCM=0; shift ;;
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --jobs|-j)        JOBS="$2"; JOBS_SET=1; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [[ "${ROCM_PATH}" == "/opt/rocm" && ! -x "/opt/rocm/bin/hipcc" ]]; then
    LATEST_CORE_ROCM="$(ls -d /opt/rocm/core-* 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${LATEST_CORE_ROCM}" && -d "${LATEST_CORE_ROCM}" ]]; then
        ROCM_PATH="${LATEST_CORE_ROCM}"
    fi
fi
if [[ ! -d "${ROCM_PATH}" || ! -x "${ROCM_PATH}/bin/hipcc" ]]; then
    LATEST_ROCM="$(ls -d /opt/rocm/core-* /opt/rocm-* 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${LATEST_ROCM}" && -d "${LATEST_ROCM}" ]]; then
        ROCM_PATH="${LATEST_ROCM}"
    fi
fi
export ROCM_PATH
export CMAKE_POLICY_VERSION_MINIMUM=3.5
ROCM_REAL="$(realpath "${ROCM_PATH}" 2>/dev/null || echo "${ROCM_PATH}")"
HIP_CLANG_BIN=""
if [[ -x "${ROCM_REAL}/lib/llvm/bin/clang++" ]]; then
    HIP_CLANG_BIN="${ROCM_REAL}/lib/llvm/bin/clang++"
elif [[ -x "${ROCM_REAL}/llvm/bin/clang++" ]]; then
    HIP_CLANG_BIN="${ROCM_REAL}/llvm/bin/clang++"
fi
HIP_GCC_DIR_FLAG=""
for ver in 13 12 14; do
    if [[ -d "/usr/lib/gcc/x86_64-linux-gnu/${ver}" && -d "/usr/include/c++/${ver}" ]]; then
        HIP_GCC_DIR_FLAG=" --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/${ver}"
        break
    fi
done
if [[ -n "${HIP_CLANG_BIN}" ]]; then
    export HIPCXX="${HIP_CLANG_BIN}${HIP_GCC_DIR_FLAG}"
    export PATH="/usr/local/go/bin:$(dirname "${HIP_CLANG_BIN}"):${ROCM_REAL}/bin:${PATH}"
else
    export PATH="/usr/local/go/bin:${ROCM_PATH}/bin:${PATH}"
fi

CMAKE_BIN="cmake"
if [[ -x /usr/bin/cmake ]]; then
    CMAKE_BIN="/usr/bin/cmake"
fi

case "${BACKEND_MODE}" in
    auto)
        if [[ -x "${ROCM_PATH}/bin/hipcc" ]] || [[ -f "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" ]]; then
            EFFECTIVE_BACKEND="rocm"
        else
            EFFECTIVE_BACKEND="cpu"
        fi
        ;;
    rocm|cpu)
        EFFECTIVE_BACKEND="${BACKEND_MODE}"
        ;;
    *)
        echo "ERROR: Invalid --backend '${BACKEND_MODE}' (must be auto, rocm, or cpu)" >&2
        exit 1
        ;;
esac

detect_version() {
    if [[ -n "${PKG_VERSION}" ]]; then
        local v="${PKG_VERSION#v}"
        echo "${v%%-*}"
        return
    fi
    if [[ -n "${GITHUB_REF_NAME:-}" && "${GITHUB_REF_NAME}" == v* ]]; then
        local gv="${GITHUB_REF_NAME#v}"
        echo "${gv%%-*}"
        return
    fi
    local raw
    raw="$(git -C "${REPO_ROOT}" describe --tags --abbrev=0 2>/dev/null || echo "0.40.17")"
    raw="${raw#v}"
    raw="${raw%%-rc*}"
    if [[ ! "${raw}" =~ ^[0-9] ]]; then
        raw="0.40.17"
    fi
    echo "${raw}"
}

VERSION="$(detect_version)"
FULL_DEB_VER="${VERSION}-${DEB_REVISION}"
DEB_ARCH="$(dpkg --print-architecture 2>/dev/null || echo "amd64")"

if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
    echo "[build-deb] Removing existing build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

# Auto-trigger build when required compiled artifacts are absent
if [[ ! -x "${REPO_ROOT}/ollama" && ! -x "${BUILD_DIR}/ollama" ]] || \
   [[ ! -x "${BUILD_DIR}/lib/ollama/llama-server" ]]; then
    DO_BUILD=1
fi
if [[ "${EFFECTIVE_BACKEND}" == "rocm" && ! -f "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" ]]; then
    DO_BUILD=1
fi

# Build tiny hidden C11 shim redirecting Ubuntu 24.04 C23 __isoc23_strto*/scanf
# calls to GLIBC_2.2.5 / GLIBC_2.7 symbols so binaries run on Debian 12 (glibc 2.36)+
prepare_glibc_compat_shim() {
    mkdir -p "${BUILD_DIR}/glibc-compat"
    local c_file="${BUILD_DIR}/glibc-compat/glibc236_compat.c"
    local o_file="${BUILD_DIR}/glibc-compat/glibc236_compat.o"
    local a_file="${BUILD_DIR}/glibc-compat/libglibc236_compat.a"
    cat > "${c_file}" <<'CEOF'
#undef _GNU_SOURCE
#undef _ISOC2X_SOURCE
#undef _ISOC23_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>

__attribute__((visibility("hidden"))) long __isoc23_strtol(const char *nptr, char **endptr, int base) { return strtol(nptr, endptr, base); }
__attribute__((visibility("hidden"))) long long __isoc23_strtoll(const char *nptr, char **endptr, int base) { return strtoll(nptr, endptr, base); }
__attribute__((visibility("hidden"))) unsigned long __isoc23_strtoul(const char *nptr, char **endptr, int base) { return strtoul(nptr, endptr, base); }
__attribute__((visibility("hidden"))) unsigned long long __isoc23_strtoull(const char *nptr, char **endptr, int base) { return strtoull(nptr, endptr, base); }
__attribute__((visibility("hidden"))) int __isoc23_sscanf(const char *str, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = vsscanf(str, fmt, ap); va_end(ap); return r;
}
__attribute__((visibility("hidden"))) int __isoc23_fscanf(FILE *stream, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = vfscanf(stream, fmt, ap); va_end(ap); return r;
}

extern double __compat_fmod(double, double);
extern float  __compat_fmodf(float, float);
__asm__(".symver __compat_fmod,fmod@GLIBC_2.2.5");
__asm__(".symver __compat_fmodf,fmodf@GLIBC_2.2.5");
__attribute__((visibility("hidden"))) double fmod(double x, double y) { return __compat_fmod(x, y); }
__attribute__((visibility("hidden"))) float  fmodf(float x, float y)  { return __compat_fmodf(x, y); }
CEOF
    gcc -std=c11 -O2 -fPIC -fno-builtin -c "${c_file}" -o "${o_file}"
    ar rcs "${a_file}" "${o_file}"
    echo "${a_file}"
}

if [[ "${DO_BUILD}" -eq 1 ]]; then
    COMPAT_ARCHIVE="$(prepare_glibc_compat_shim)"
    OUTER_JOBS="${JOBS}"
    LOW_MEM_HOST=0
    if [[ -r /proc/meminfo ]]; then
        MEM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
        if [[ -n "${MEM_KB}" && "${MEM_KB}" -lt 24000000 ]]; then
            LOW_MEM_HOST=1
            # Serialize outer ExternalProject subbuilds (CPU first, then ROCm, then Go)
            # so 16 GiB CI runners never run two subbuild trees simultaneously.
            OUTER_JOBS=1
        fi
    fi

    CMAKE_ARGS=(
        -S "${REPO_ROOT}"
        -B "${BUILD_DIR}"
        -G Ninja
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_PREFIX=/opt/ollama
        -DOLLAMA_VERSION="${VERSION}"
        -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--whole-archive ${COMPAT_ARCHIVE} -Wl,--no-whole-archive -lm"
        -DCMAKE_MODULE_LINKER_FLAGS="-Wl,--whole-archive ${COMPAT_ARCHIVE} -Wl,--no-whole-archive -lm"
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,--whole-archive ${COMPAT_ARCHIVE} -Wl,--no-whole-archive -lm"
    )
    if [[ "${EFFECTIVE_BACKEND}" == "rocm" ]]; then
        if [[ "${LOW_MEM_HOST}" -eq 1 ]]; then
            if [[ "${JOBS_SET}" -eq 0 && "${JOBS}" -gt 2 ]]; then
                JOBS=2
            fi
            CMAKE_ARGS+=(-DCMAKE_HIP_FLAGS="-parallel-jobs=2 -Wno-pass-failed")
        fi
        echo "[build-deb] Building Ollama ${VERSION} (CPU + ROCm ${HIP_ARCH} via ${ROCM_PATH}) using ${JOBS} inner / ${OUTER_JOBS} outer jobs..."
        if [[ -n "${GGML_HIP_NO_VMM:-}" ]]; then
            NO_VMM_FLAG="${GGML_HIP_NO_VMM}"
        else
            # Enable HIP VMM whenever any discrete CDNA / RDNA1-3 architecture is targeted
            # (ggml-cuda.cu also enforces a per-device runtime guard disabling VMM on RDNA4 gfx12xx and APUs).
            # If building exclusively for RDNA4 (gfx12*) or APU-only targets (gfx1102/1103/115*), omit VMM at compile time too.
            NO_VMM_FLAG="ON"
            IFS=';,' read -r -a VMM_ARCH_LIST <<< "${HIP_ARCH}"
            for raw_vmm_arch in "${VMM_ARCH_LIST[@]}"; do
                vmm_arch_base="${raw_vmm_arch%%:*}"
                vmm_arch_base="${vmm_arch_base//[[:space:]]/}"
                [[ -n "${vmm_arch_base}" ]] || continue
                case "${vmm_arch_base}" in
                    gfx12*|gfx1103|gfx115*) ;;
                    *) NO_VMM_FLAG="OFF"; break ;;
                esac
            done
        fi
        if [[ -n "${HIP_CLANG_BIN}" ]]; then
            CMAKE_ARGS+=(-DCMAKE_HIP_COMPILER="${HIP_CLANG_BIN}")
        fi
        CMAKE_ARGS+=(
            -DOLLAMA_BUILD_PARALLEL="${JOBS}"
            -DOLLAMA_LLAMA_BACKENDS="rocm_v7_2"
            -DCMAKE_PREFIX_PATH="${ROCM_PATH}"
            -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCH}"
            -DAMDGPU_TARGETS="${HIP_ARCH}"
            -DGGML_HIP_GRAPHS=ON
            -DGGML_HIP_MMQ_MFMA=ON
            -DGGML_HIP_NO_VMM="${NO_VMM_FLAG}"
            -DGGML_HIP_RCCL=ON
        )
    else
        echo "[build-deb] Building Ollama ${VERSION} (CPU multi-ISA backend) using ${JOBS} inner / ${OUTER_JOBS} outer jobs..."
        CMAKE_ARGS+=(
            -DOLLAMA_BUILD_PARALLEL="${JOBS}"
            -DOLLAMA_LLAMA_BACKENDS=""
        )
    fi

    export CMAKE_BUILD_PARALLEL_LEVEL="${JOBS}"
    "${CMAKE_BIN}" "${CMAKE_ARGS[@]}"
    "${CMAKE_BIN}" --build "${BUILD_DIR}" -j "${OUTER_JOBS}"

    echo "[build-deb] Compiling Go CLI/server binary..."
    (
        cd "${REPO_ROOT}"
        CGO_ENABLED=1 go build -trimpath \
            -ldflags="-w -s -X=github.com/ollama/ollama/version.Version=${VERSION} -X=github.com/ollama/ollama/server.mode=release" \
            -o "${REPO_ROOT}/ollama" .
    )
fi

OLLAMA_BIN="${REPO_ROOT}/ollama"
if [[ ! -x "${OLLAMA_BIN}" && -x "${BUILD_DIR}/ollama" ]]; then
    OLLAMA_BIN="${BUILD_DIR}/ollama"
fi
if [[ ! -x "${OLLAMA_BIN}" ]] || [[ ! -x "${BUILD_DIR}/lib/ollama/llama-server" ]]; then
    echo "ERROR: Missing compiled Ollama or llama-server artifacts." >&2
    exit 1
fi

detect_min_glibc() {
    local root_dir="$1"
    local elf_files=()
    while IFS= read -r -d '' f; do
        if [[ ! -L "${f}" ]] && head -c 4 "${f}" 2>/dev/null | grep -q $'\x7fELF'; then
            elf_files+=("${f}")
        fi
    done < <(find "${root_dir}" -path "${root_dir}/DEBIAN" -prune -o -type f -print0)

    if [[ "${#elf_files[@]}" -eq 0 ]]; then
        echo "2.31"
        return
    fi
    local detected
    detected="$(objdump -T "${elf_files[@]}" 2>/dev/null | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' | sed 's/^GLIBC_//' | sort -uV | tail -n 1 || true)"
    echo "${detected:-2.31}"
}

strip_elf_tree() {
    local root_dir="$1"
    while IFS= read -r -d '' f; do
        if [[ ! -L "${f}" ]] && head -c 4 "${f}" 2>/dev/null | grep -q $'\x7fELF'; then
            # Preserve custom PT_LOAD alignment injected by AMD's rocm-kpack post-linker
            if readelf -S "${f}" 2>/dev/null | grep -q '\.rocm_kpack_ref'; then
                continue
            fi
            strip --strip-unneeded "${f}" 2>/dev/null || true
        fi
    done < <(find "${root_dir}" -path "${root_dir}/DEBIAN" -prune -o -type f -print0)
}

normalize_stage_permissions() {
    local root_dir="$1"
    find "${root_dir}" -type d -exec chmod 0755 {} +
    find "${root_dir}" -path "${root_dir}/DEBIAN" -prune -o -type f ! -type l -exec chmod 0644 {} +
    for exe in \
        "${root_dir}/opt/ollama/bin/ollama" \
        "${root_dir}/opt/ollama/lib/ollama/llama-server" \
        "${root_dir}/opt/ollama/lib/ollama/llama-quantize" \
        "${root_dir}/DEBIAN/preinst" \
        "${root_dir}/DEBIAN/postinst" \
        "${root_dir}/DEBIAN/prerm" \
        "${root_dir}/DEBIAN/postrm"; do
        if [[ -f "${exe}" ]]; then
            chmod 0755 "${exe}"
        fi
    done
}

build_one_deb() {
    local stage_dir="$1"
    local deb_out="$2"
    local check_inner_files="${3:-0}"

    normalize_stage_permissions "${stage_dir}"

    if [[ "${check_inner_files}" -eq 1 ]]; then
        while IFS=$'\t' read -r sz path; do
            if [[ "${sz}" -gt "${MAX_DEB_BYTES}" ]]; then
                echo "ERROR: Staged file exceeds 95 MB limit (${sz} bytes): ${path}" >&2
                exit 1
            fi
        done < <(find "${stage_dir}" -path "${stage_dir}/DEBIAN" -prune -o -type f -printf '%s\t%p\n')
    fi

    echo "[build-deb] Building ${deb_out}..."
    dpkg-deb --build --root-owner-group -Zxz -z3 "${stage_dir}" "${deb_out}"

    local deb_bytes
    deb_bytes="$(stat -c '%s' "${deb_out}")"
    if [[ "${deb_bytes}" -gt "${MAX_DEB_BYTES}" ]]; then
        echo "ERROR: Built .deb exceeds 95 MB GitHub limit (${deb_bytes} bytes > ${MAX_DEB_BYTES}): ${deb_out}" >&2
        exit 1
    fi
    printf "[build-deb] Built %-56s (%.2f MB)\n" "$(basename "${deb_out}")" "$(awk "BEGIN {print ${deb_bytes}/(1024*1024)}")"
    rm -rf "${stage_dir}"
}

rm -rf "${STAGE_BASE}" "${OUT_DIR}"
mkdir -p "${STAGE_BASE}" "${OUT_DIR}"

# ==============================================================================
# Package 1: Core `ollama` CLI, systemd service, upgrade-safe conffile & CPU runner
# ==============================================================================
CORE_STAGE="${STAGE_BASE}/ollama_${FULL_DEB_VER}_${DEB_ARCH}"
mkdir -p \
    "${CORE_STAGE}/DEBIAN" \
    "${CORE_STAGE}/opt/ollama/bin" \
    "${CORE_STAGE}/opt/ollama/lib/ollama" \
    "${CORE_STAGE}/usr/bin" \
    "${CORE_STAGE}/etc/ollama" \
    "${CORE_STAGE}/usr/lib/systemd/system"

install -m 0755 "${OLLAMA_BIN}" "${CORE_STAGE}/opt/ollama/bin/ollama"
ln -sf ../../opt/ollama/bin/ollama "${CORE_STAGE}/usr/bin/ollama"

for item in "${BUILD_DIR}/lib/ollama/"*; do
    base="$(basename "${item}")"
    if [[ "${base}" == "rocm_v7_2" || "${base}" == cuda_* || "${base}" == "vulkan" ]]; then
        continue
    fi
    cp -a "${item}" "${CORE_STAGE}/opt/ollama/lib/ollama/"
done

strip_elf_tree "${CORE_STAGE}"

cat > "${CORE_STAGE}/etc/ollama/ollama.env" <<'ENVEOF'
# ==============================================================================
# Ollama Service Configuration (/etc/ollama/ollama.env)
# Registered in DEBIAN/conffiles — preserved across `apt upgrade`.
# ==============================================================================

# First-install safety guard:
# Review the settings below for this host/LXC, then change CHANGE_ME to "ready"
# (or remove OLLAMA_INITIAL_SETUP) and run: sudo systemctl start ollama.service
OLLAMA_INITIAL_SETUP=CHANGE_ME

# --- Network & Model Storage ---
OLLAMA_HOST=127.0.0.1:11434
OLLAMA_MODELS=/var/lib/ollama/models
# OLLAMA_ORIGINS=https://chat.example.internal

# --- Fork Serving, KV Cache & Multi-GPU Features ---
OLLAMA_FLASH_ATTENTION=1
# Auto-matches GGUF model weight precision when unset (f16 for 16/32-bit models, q8_0 for <=8-bit quantized models):
# OLLAMA_KV_CACHE_TYPE=q8_0
OLLAMA_GPU_ONLY=false
OLLAMA_SPLIT_MODE=auto
# OLLAMA_TENSOR_SPLIT=2,1
# OLLAMA_TP_THRESHOLD_GB=
# OLLAMA_MAX_REPLICAS_PER_MODEL=0
# OLLAMA_KV_VRAM_BUDGET=0.85
# OLLAMA_HOST_KV_CACHE_GB=0
# Auto-expands virtual context up to GGUF n_ctx_train on VMM GPUs when unset:
# OLLAMA_CONTEXT_LENGTH=32768
# Auto-scales up to 256 virtual slots with live HBM2 admission on VMM GPUs when unset:
# OLLAMA_NUM_PARALLEL=4
# OLLAMA_KEEP_ALIVE=30m

# --- Runtime Library Search Path ---
LD_LIBRARY_PATH=/opt/ollama/lib/ollama:/opt/ollama/lib/ollama/rocm_v7_2:/opt/rocm/lib

# --- AMD Instinct MI100 (gfx908) Optional Kernel Optimizations ---
GGML_HIP_GEMM_AUTOTUNE_GFX908=1
GGML_HIP_GEMM_AUTOTUNE_CACHE=/var/cache/ollama/gfx908-gemm.tsv
GGML_HIP_IQ4_NL_FUSED_GFX908=1
GGML_HIP_DISABLE_GFX908_M2_GATE_FUSION=1
GGML_HIP_FATTN_LONGCTX_GFX908=1
GGML_HIP_FATTN_MMA_HS512=1
ENVEOF

cat > "${CORE_STAGE}/usr/lib/systemd/system/ollama.service" <<'SVCEOF'
[Unit]
Description=Ollama Local LLM Inference Daemon
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ollama
Group=ollama
UMask=0027
WorkingDirectory=/var/lib/ollama
Environment="HOME=/var/lib/ollama"
Environment="OLLAMA_MODELS=/var/lib/ollama/models"
Environment="PATH=/opt/ollama/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
EnvironmentFile=/etc/ollama/ollama.env
ExecStart=/opt/ollama/bin/ollama serve
Restart=on-failure
RestartSec=3
TimeoutStopSec=30
KillMode=mixed
NoNewPrivileges=true
PrivateTmp=true
LimitNOFILE=1048576
LimitMEMLOCK=infinity
SyslogIdentifier=ollama

[Install]
WantedBy=multi-user.target
SVCEOF

cat > "${CORE_STAGE}/DEBIAN/conffiles" <<'CNFEOF'
/etc/ollama/ollama.env
CNFEOF

cat > "${CORE_STAGE}/DEBIAN/postinst" <<'POSTEOF'
#!/bin/sh
set -e

if [ "$1" = "configure" ]; then
    if ! getent group ollama >/dev/null 2>&1; then
        groupadd --system ollama
    fi
    if ! id -u ollama >/dev/null 2>&1; then
        useradd --system --gid ollama --home-dir /var/lib/ollama --create-home --shell /usr/sbin/nologin ollama
    fi

    for grp in video render; do
        if getent group "$grp" >/dev/null 2>&1; then
            usermod -aG "$grp" ollama 2>/dev/null || true
        fi
    done

    install -d -m 0750 -o ollama -g ollama /var/lib/ollama /var/lib/ollama/models /var/cache/ollama
    install -d -m 0755 /etc/ollama

    if [ -f /etc/ollama/ollama.env ]; then
        chown root:ollama /etc/ollama/ollama.env
        chmod 0640 /etc/ollama/ollama.env
    fi

    if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
        systemctl daemon-reload || true
        systemctl enable ollama.service >/dev/null 2>&1 || true
    fi

    if [ -f /etc/ollama/ollama.env ] && grep -q "CHANGE_ME" /etc/ollama/ollama.env; then
        echo "======================================================================"
        echo "ollama installed, but /etc/ollama/ollama.env still contains CHANGE_ME."
        echo "Edit /etc/ollama/ollama.env for this host, then start the service:"
        echo "  sudo editor /etc/ollama/ollama.env"
        echo "  sudo systemctl start ollama.service"
        echo "======================================================================"
        exit 0
    fi

    if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
        systemctl restart ollama.service || true
    fi
fi

exit 0
POSTEOF

cat > "${CORE_STAGE}/DEBIAN/prerm" <<'PRERMEOF'
#!/bin/sh
set -e

case "$1" in
    remove)
        if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
            systemctl stop ollama.service >/dev/null 2>&1 || true
            systemctl disable ollama.service >/dev/null 2>&1 || true
        fi
        ;;
    upgrade|deconfigure)
        if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
            systemctl stop ollama.service >/dev/null 2>&1 || true
        fi
        ;;
esac

exit 0
PRERMEOF

cat > "${CORE_STAGE}/DEBIAN/postrm" <<'POSTRMEOF'
#!/bin/sh
set -e

if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
    systemctl daemon-reload >/dev/null 2>&1 || true
fi

if [ "$1" = "purge" ]; then
    rm -rf /etc/ollama /var/cache/ollama
fi

exit 0
POSTRMEOF

sh -n "${CORE_STAGE}/DEBIAN/postinst" "${CORE_STAGE}/DEBIAN/prerm" "${CORE_STAGE}/DEBIAN/postrm"

CORE_MIN_GLIBC="$(detect_min_glibc "${CORE_STAGE}")"
CORE_KB="$(du -sk "${CORE_STAGE}" | awk '{print $1}')"
ROCM_RECOMMENDS=""
if [[ "${EFFECTIVE_BACKEND}" == "rocm" ]]; then
    if [[ "${BUNDLE_ROCM}" -eq 1 ]]; then
        ROCM_RECOMMENDS=$'\n'"Recommends: ollama-rocm-hip (= ${FULL_DEB_VER})"
    else
        ROCM_RECOMMENDS=$'\n'"Recommends: ollama-rocm-hip (= ${FULL_DEB_VER})"
    fi
fi

cat > "${CORE_STAGE}/DEBIAN/control" <<CTLEOF
Package: ollama
Version: ${FULL_DEB_VER}
Section: science
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${CORE_KB}
Maintainer: ${DEB_MAINTAINER}
Depends: libc6 (>= ${CORE_MIN_GLIBC}), libstdc++6 (>= 12), libgcc-s1, ca-certificates, adduser${ROCM_RECOMMENDS}
Provides: ollama
Conflicts: ollama-gfx908
Replaces: ollama, ollama-gfx908
Description: High-performance Ollama LLM server with Paged/Radix KV & Multi-GPU TP
 Self-contained Ollama CLI and daemon featuring 16-token block-paged KV pools,
 zero-copy LRU RadixAttention, hybrid Gated DeltaNet / SSM + MTP checkpointing,
 elastic multi-GPU replica scheduling, Tensor Parallelism, and Host-RAM L2 KV
 cache offloading. Includes multi-ISA x86_64 CPU llama-server runtime.
CTLEOF

build_one_deb "${CORE_STAGE}" "${OUT_DIR}/ollama_${FULL_DEB_VER}_${DEB_ARCH}.deb" 1

# ==============================================================================
# Packages 2..5: Modular sub-95MB ROCm GPU backend & self-contained runtime .debs
# ==============================================================================
if [[ "${EFFECTIVE_BACKEND}" == "rocm" ]]; then
    if [[ ! -f "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" ]]; then
        echo "ERROR: Expected ROCm backend library ${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so not found." >&2
        exit 1
    fi

    HIP_STAGE="${STAGE_BASE}/ollama-rocm-hip_${FULL_DEB_VER}_${DEB_ARCH}"
    mkdir -p "${HIP_STAGE}/DEBIAN" "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2"
    install -m 0644 "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" \
        "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/libggml-hip.so"

    HIP_EXTRA_DEPS=""
    if [[ "${BUNDLE_ROCM}" -eq 1 ]]; then
        echo "[build-deb] Staging modular self-contained ROCm (${HIP_ARCH}) runtime packages (< 95 MB each)..."

        for pattern in \
            "libamdhip64.so*" \
            "libhsa-runtime64.so*" \
            "libhipblas.so*" \
            "librocm_smi64.so*" \
            "libamd_smi.so*" \
            "librocprofiler-register.so*" \
            "librocm_kpack.so*" \
            "librocm-core.so*" \
            "libroctx64.so*"; do
            for candidate in "${ROCM_PATH}/lib/"${pattern}; do
                if [[ -e "${candidate}" ]]; then
                    cp -a "${candidate}" "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/"
                fi
            done
        done

        # Bundle ROCm 10+ portable rocm_sysdeps runtime libraries (excluding unused Mesa video drivers & static archives)
        if [[ -d "${ROCM_PATH}/lib/rocm_sysdeps/lib" ]]; then
            mkdir -p "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/rocm_sysdeps/lib"
            for candidate in "${ROCM_PATH}/lib/rocm_sysdeps/lib/"*.so*; do
                [[ -e "${candidate}" ]] || continue
                base_so="$(basename "${candidate}")"
                case "${base_so}" in
                    *gallium*|*va.so*|*va-*|*vdpau*) continue ;;
                esac
                cp -a "${candidate}" "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/rocm_sysdeps/lib/"
            done
        fi

        # Bundle OpenMP runtime if present under ROCm's LLVM tree (referenced by hipBLASLt / TensileLite)
        if [[ -d "${ROCM_PATH}/lib/llvm/lib" ]]; then
            for omp_rel in "libomp.so" "libomp.so.5" "x86_64-unknown-linux-gnu/libomp.so" "x86_64-unknown-linux-gnu/libomp.so.5"; do
                if [[ -e "${ROCM_PATH}/lib/llvm/lib/${omp_rel}" ]]; then
                    mkdir -p "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/llvm/lib/$(dirname "${omp_rel}")"
                    cp -a "${ROCM_PATH}/lib/llvm/lib/${omp_rel}" \
                        "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/llvm/lib/${omp_rel}"
                fi
            done
        fi

        # Build compact librocsolver.so.0 stub satisfying libhipblas.so RTLD_NOW symbol resolution
        HIPBLAS_REAL="$(find "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2" -maxdepth 1 -name 'libhipblas.so.*' ! -type l | head -n 1)"
        if [[ -n "${HIPBLAS_REAL}" ]] && nm -D -u "${HIPBLAS_REAL}" 2>/dev/null | grep -q "rocsolver_"; then
            STUB_C="${STAGE_BASE}/rocsolver_stub.c"
            nm -D -u "${HIPBLAS_REAL}" | awk '{print $NF}' | grep -E "^rocsolver_" | sed 's/@.*//' | sort -u \
                | awk '{print "int " $1 "(void) { return 0; }"}' > "${STUB_C}"
            gcc -shared -fPIC -O2 -Wl,-soname,librocsolver.so.0 \
                -o "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/librocsolver.so.0" "${STUB_C}"
            rm -f "${STUB_C}"
        fi

        mkdir -p "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/rocblas/library"
        IFS=';,' read -r -a STAGE_ARCH_LIST <<< "${HIP_ARCH}"
        for raw_arch in "${STAGE_ARCH_LIST[@]}"; do
            arch_base="${raw_arch%%:*}"
            arch_base="${arch_base//[[:space:]]/}"
            [[ -n "${arch_base}" ]] || continue
            if [[ -d "${ROCM_PATH}/lib/rocblas/library/${arch_base}" ]]; then
                cp -a "${ROCM_PATH}/lib/rocblas/library/${arch_base}" \
                    "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/rocblas/library/"
            fi
            for cand in "${ROCM_PATH}/lib/rocblas/library/"*"${arch_base}"*; do
                if [[ -f "${cand}" || -L "${cand}" ]]; then
                    cp -a "${cand}" "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/rocblas/library/"
                fi
            done
        done
        for fb in "${ROCM_PATH}/lib/rocblas/library/"*fallback.dat; do
            [[ -e "${fb}" ]] && cp -a "${fb}" "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/rocblas/library/"
        done

        # Companion package: ollama-rocm-comgr
        COMGR_STAGE="${STAGE_BASE}/ollama-rocm-comgr_${FULL_DEB_VER}_${DEB_ARCH}"
        mkdir -p "${COMGR_STAGE}/DEBIAN" "${COMGR_STAGE}/opt/ollama/lib/ollama/rocm_v7_2"
        for candidate in "${ROCM_PATH}/lib/"libamd_comgr.so* "${ROCM_PATH}/lib/llvm/lib/"libamd_comgr.so*; do
            [[ -e "${candidate}" ]] && cp -a "${candidate}" "${COMGR_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/"
        done
        strip_elf_tree "${COMGR_STAGE}"
        COMGR_GLIBC="$(detect_min_glibc "${COMGR_STAGE}")"
        COMGR_KB="$(du -sk "${COMGR_STAGE}" | awk '{print $1}')"
        cat > "${COMGR_STAGE}/DEBIAN/control" <<CTLEOF
Package: ollama-rocm-comgr
Version: ${FULL_DEB_VER}
Section: libs
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${COMGR_KB}
Maintainer: ${DEB_MAINTAINER}
Depends: ollama (= ${FULL_DEB_VER}), libc6 (>= ${COMGR_GLIBC}), libstdc++6 (>= 12), libgcc-s1, zlib1g
Description: Bundled AMD ROCm Code Object Manager runtime for Ollama
 Self-contained libamd_comgr runtime library for Ollama ROCm GPU inference.
CTLEOF
        build_one_deb "${COMGR_STAGE}" "${OUT_DIR}/ollama-rocm-comgr_${FULL_DEB_VER}_${DEB_ARCH}.deb" 0

        # Companion package: ollama-rocm-blas
        BLAS_STAGE="${STAGE_BASE}/ollama-rocm-blas_${FULL_DEB_VER}_${DEB_ARCH}"
        mkdir -p "${BLAS_STAGE}/DEBIAN" "${BLAS_STAGE}/opt/ollama/lib/ollama/rocm_v7_2"
        for pattern in \
            "librocblas.so*" \
            "libhipblaslt.so*" \
            "libtensilelite-host.so*" \
            "liborigami.so*" \
            "librocroller.so*"; do
            for candidate in "${ROCM_PATH}/lib/"${pattern}; do
                [[ -e "${candidate}" ]] && cp -a "${candidate}" "${BLAS_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/"
            done
        done
        for raw_arch in "${STAGE_ARCH_LIST[@]}"; do
            arch_base="${raw_arch%%:*}"
            arch_base="${arch_base//[[:space:]]/}"
            if [[ -n "${arch_base}" && -f "${ROCM_PATH}/.kpack/blas_lib_${arch_base}.kpack" ]]; then
                mkdir -p "${BLAS_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/.kpack"
                cp -a "${ROCM_PATH}/.kpack/blas_lib_${arch_base}.kpack" \
                    "${BLAS_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/.kpack/"
            fi
        done
        strip_elf_tree "${BLAS_STAGE}"
        BLAS_GLIBC="$(detect_min_glibc "${BLAS_STAGE}")"
        BLAS_KB="$(du -sk "${BLAS_STAGE}" | awk '{print $1}')"
        cat > "${BLAS_STAGE}/DEBIAN/control" <<CTLEOF
Package: ollama-rocm-blas
Version: ${FULL_DEB_VER}
Section: libs
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${BLAS_KB}
Maintainer: ${DEB_MAINTAINER}
Depends: ollama (= ${FULL_DEB_VER}), libc6 (>= ${BLAS_GLIBC}), libstdc++6 (>= 12), libgcc-s1
Description: Bundled AMD rocBLAS runtime library for Ollama
 Self-contained librocblas runtime library for Ollama ROCm GPU inference.
CTLEOF
        build_one_deb "${BLAS_STAGE}" "${OUT_DIR}/ollama-rocm-blas_${FULL_DEB_VER}_${DEB_ARCH}.deb" 0

        # Companion package: ollama-rocm-rccl
        RCCL_STAGE="${STAGE_BASE}/ollama-rocm-rccl_${FULL_DEB_VER}_${DEB_ARCH}"
        mkdir -p "${RCCL_STAGE}/DEBIAN" "${RCCL_STAGE}/opt/ollama/lib/ollama/rocm_v7_2"
        for candidate in "${ROCM_PATH}/lib/"librccl.so*; do
            [[ -e "${candidate}" ]] && cp -a "${candidate}" "${RCCL_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/"
        done
        for raw_arch in "${STAGE_ARCH_LIST[@]}"; do
            arch_base="${raw_arch%%:*}"
            arch_base="${arch_base//[[:space:]]/}"
            if [[ -n "${arch_base}" && -f "${ROCM_PATH}/.kpack/rccl_lib_${arch_base}.kpack" ]]; then
                mkdir -p "${RCCL_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/.kpack"
                cp -a "${ROCM_PATH}/.kpack/rccl_lib_${arch_base}.kpack" \
                    "${RCCL_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/.kpack/"
            fi
        done
        strip_elf_tree "${RCCL_STAGE}"
        RCCL_GLIBC="$(detect_min_glibc "${RCCL_STAGE}")"
        RCCL_KB="$(du -sk "${RCCL_STAGE}" | awk '{print $1}')"
        cat > "${RCCL_STAGE}/DEBIAN/control" <<CTLEOF
Package: ollama-rocm-rccl
Version: ${FULL_DEB_VER}
Section: libs
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${RCCL_KB}
Maintainer: ${DEB_MAINTAINER}
Depends: ollama (= ${FULL_DEB_VER}), libc6 (>= ${RCCL_GLIBC}), libstdc++6 (>= 12), libgcc-s1
Description: Bundled AMD RCCL multi-GPU Tensor Parallel collectives for Ollama
 Self-contained librccl runtime library for Ollama multi-GPU Tensor Parallelism.
CTLEOF
        build_one_deb "${RCCL_STAGE}" "${OUT_DIR}/ollama-rocm-rccl_${FULL_DEB_VER}_${DEB_ARCH}.deb" 0

        HIP_EXTRA_DEPS=", ollama-rocm-comgr (= ${FULL_DEB_VER}), ollama-rocm-blas (= ${FULL_DEB_VER}), ollama-rocm-rccl (= ${FULL_DEB_VER})"
    fi

    if command -v patchelf >/dev/null 2>&1 && [[ -f "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/libggml-hip.so" ]]; then
        patchelf --force-rpath --set-rpath '$ORIGIN:$ORIGIN/..:$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu' \
            "${HIP_STAGE}/opt/ollama/lib/ollama/rocm_v7_2/libggml-hip.so"
    fi
    strip_elf_tree "${HIP_STAGE}"
    HIP_GLIBC="$(detect_min_glibc "${HIP_STAGE}")"
    HIP_KB="$(du -sk "${HIP_STAGE}" | awk '{print $1}')"
    cat > "${HIP_STAGE}/DEBIAN/control" <<CTLEOF
Package: ollama-rocm-hip
Version: ${FULL_DEB_VER}
Section: science
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${HIP_KB}
Maintainer: ${DEB_MAINTAINER}
Depends: ollama (= ${FULL_DEB_VER})${HIP_EXTRA_DEPS}, libc6 (>= ${HIP_GLIBC}), libstdc++6 (>= 12), libgcc-s1, zlib1g
Description: AMD ROCm HIP (${HIP_ARCH}) GPU backend and Tensile kernels for Ollama
 Native ggml-hip backend, HIP/HSA runtime libraries, and Tensile GEMM kernels
 (${HIP_ARCH}) for Ollama GPU inference.
CTLEOF
    build_one_deb "${HIP_STAGE}" "${OUT_DIR}/ollama-rocm-hip_${FULL_DEB_VER}_${DEB_ARCH}.deb" 0
fi

echo "[build-deb] Generating local APT Packages index in ${OUT_DIR}..."
(
    cd "${OUT_DIR}"
    dpkg-scanpackages --multiversion . /dev/null > Packages
    gzip -9c Packages > Packages.gz
)

echo "[build-deb] Complete. All packages in ${OUT_DIR} verified < 95 MB:"
ls -lh "${OUT_DIR}"/*.deb
