#!/usr/bin/env bash
# ==============================================================================
# Build and package Ollama (ROCm / AMD Instinct MI100 gfx908) as a .deb archive.
#
# Usage:
#   ./scripts/build_deb.sh [options]
#
# Options:
#   --build               Compile Ollama and ROCm HIP backend before packaging
#   --clean-build         Remove ./build and compile cleanly from scratch
#   --version <ver>       Override package version (default: git tag)
#   --arch <hip_arch>     Target ROCm GPU architecture (default: gfx908)
#   --rocm-path <path>    ROCm SDK/runtime root (default: /opt/rocm)
#   --no-bundle-rocm      Link against host /opt/rocm/lib instead of bundling
#   --jobs <N>            Parallel build jobs (default: nproc)
#   -h, --help            Show help
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
DIST_DIR="${REPO_ROOT}/dist"

DO_BUILD=0
CLEAN_BUILD=0
BUNDLE_ROCM=1
HIP_ARCH="${HIP_ARCH:-gfx908}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
JOBS="$(nproc)"
PKG_VERSION=""

usage() {
    sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build)          DO_BUILD=1; shift ;;
        --clean-build)    DO_BUILD=1; CLEAN_BUILD=1; shift ;;
        --version)        PKG_VERSION="$2"; shift 2 ;;
        --arch)           HIP_ARCH="$2"; shift 2 ;;
        --rocm-path)      ROCM_PATH="$2"; shift 2 ;;
        --no-bundle-rocm) BUNDLE_ROCM=0; shift ;;
        --jobs|-j)        JOBS="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

export PATH="/usr/local/go/bin:${ROCM_PATH}/bin:${PATH}"

detect_version() {
    if [[ -n "${PKG_VERSION}" ]]; then
        echo "${PKG_VERSION#v}"
        return
    fi
    local raw
    raw="$(git -C "${REPO_ROOT}" describe --tags --abbrev=0 2>/dev/null || git -C "${REPO_ROOT}" describe --tags --always 2>/dev/null || echo "0.0.0")"
    raw="${raw#v}"
    # Strip pre-release suffixes like -rc0 if sitting on a release tag commit
    echo "${raw%%-rc*}"
}

VERSION="$(detect_version)"
DEB_ARCH="$(dpkg --print-architecture 2>/dev/null || echo "amd64")"
DEB_REVISION="${DEB_REVISION:-1}"
PKG_NAME="ollama"

if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
    echo "[build_deb] Removing existing build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

# Auto-trigger build if artifacts are missing
if [[ ! -x "${REPO_ROOT}/ollama" && ! -x "${BUILD_DIR}/ollama" ]] || \
   [[ ! -f "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" ]]; then
    DO_BUILD=1
fi

if [[ "${DO_BUILD}" -eq 1 ]]; then
    echo "[build_deb] Building Ollama ${VERSION} for ROCm (${HIP_ARCH}) using ${JOBS} jobs..."
    cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DOLLAMA_VERSION="${VERSION}" \
        -DOLLAMA_LLAMA_BACKENDS="rocm_v7_2" \
        -DCMAKE_PREFIX_PATH="${ROCM_PATH}" \
        -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCH}" \
        -DAMDGPU_TARGETS="${HIP_ARCH}" \
        -DGGML_HIP_GRAPHS=ON \
        -DGGML_HIP_MMQ_MFMA=ON \
        -DGGML_HIP_NO_VMM=ON \
        -DGGML_HIP_RCCL=ON

    cmake --build "${BUILD_DIR}" -j "${JOBS}"

    if [[ ! -x "${REPO_ROOT}/ollama" && ! -x "${BUILD_DIR}/ollama" ]]; then
        echo "[build_deb] Compiling Go CLI/server binary..."
        (
            cd "${REPO_ROOT}"
            go build -trimpath \
                -ldflags="-w -s -X=github.com/ollama/ollama/version.Version=${VERSION} -X=github.com/ollama/ollama/server.mode=release" \
                -o "${REPO_ROOT}/ollama" .
        )
    fi
fi

OLLAMA_BIN="${REPO_ROOT}/ollama"
if [[ ! -x "${OLLAMA_BIN}" && -x "${BUILD_DIR}/ollama" ]]; then
    OLLAMA_BIN="${BUILD_DIR}/ollama"
fi

if [[ ! -x "${OLLAMA_BIN}" ]] || [[ ! -f "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" ]]; then
    echo "ERROR: Missing build artifacts (${OLLAMA_BIN} or libggml-hip.so)." >&2
    exit 1
fi

STAGE_ROOT="${BUILD_DIR}/deb-staging/${PKG_NAME}_${VERSION}-${DEB_REVISION}_${DEB_ARCH}"
echo "[build_deb] Staging Debian package in ${STAGE_ROOT}..."
rm -rf "${STAGE_ROOT}"
mkdir -p \
    "${STAGE_ROOT}/DEBIAN" \
    "${STAGE_ROOT}/usr/local/bin" \
    "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2" \
    "${STAGE_ROOT}/usr/local/share/ollama" \
    "${STAGE_ROOT}/var/cache/ollama" \
    "${STAGE_ROOT}/etc/ollama" \
    "${STAGE_ROOT}/etc/systemd/system/ollama.service.d"

# 1. Install Ollama binary
install -m 0755 "${OLLAMA_BIN}" "${STAGE_ROOT}/usr/local/bin/ollama"

# 2. Install runner & CPU backend libraries
cp -a "${BUILD_DIR}/lib/ollama/"* "${STAGE_ROOT}/usr/local/lib/ollama/"
rm -rf "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2"
mkdir -p "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2"

# 3. Install HIP backend library & ROCm runtime dependencies
install -m 0755 "${BUILD_DIR}/lib/ollama/rocm_v7_2/libggml-hip.so" \
    "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/libggml-hip.so"

if [[ "${BUNDLE_ROCM}" -eq 1 ]]; then
    echo "[build_deb] Bundling standalone ROCm (${HIP_ARCH}) runtime libraries..."
    for pattern in \
        "libamd_comgr.so*" \
        "libamdhip64.so*" \
        "libhsa-runtime64.so*" \
        "libhipblas.so*" \
        "librocblas.so*" \
        "librccl.so*" \
        "librocm_smi64.so*" \
        "librocprofiler-register.so*" \
        "libdrm.so*" \
        "libdrm_amdgpu.so*" \
        "libelf*.so*" \
        "libnuma.so*" \
        "libtinfo.so*"; do
        matched=0
        for candidate in "${BUILD_DIR}/lib/ollama/rocm_v7_2/"${pattern}; do
            if [[ -e "${candidate}" ]]; then
                cp -a "${candidate}" "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/"
                matched=1
            fi
        done
        if [[ "${matched}" -eq 0 ]]; then
            for candidate in "${ROCM_PATH}/lib/"${pattern}; do
                if [[ -e "${candidate}" ]]; then
                    cp -a "${candidate}" "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/"
                fi
            done
        fi
    done

    # libhipblas.so links against rocsolver_* symbols that ggml-hip never invokes,
    # but dlopen(..., RTLD_NOW) resolves all symbols at load time. Generate a
    # minimal stub librocsolver.so.0 so we do not ship 1.7 GB of unused solver code.
    HIPBLAS_REAL="$(find "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2" -maxdepth 1 -name 'libhipblas.so.*' ! -type l | head -n 1)"
    if [[ -n "${HIPBLAS_REAL}" ]] && nm -D -u "${HIPBLAS_REAL}" 2>/dev/null | grep -q "rocsolver_"; then
        STUB_C="${BUILD_DIR}/deb-staging/rocsolver_stub.c"
        nm -D -u "${HIPBLAS_REAL}" | awk '{print $NF}' | grep -E "^rocsolver_" | sed 's/@.*//' | sort -u \
            | awk '{print "int " $1 "(void) { return 0; }"}' > "${STUB_C}"
        gcc -shared -fPIC -O2 -Wl,-soname,librocsolver.so.0 \
            -o "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/librocsolver.so.0" "${STUB_C}"
        rm -f "${STUB_C}"
    fi

    mkdir -p "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/rocblas/library"
    cp -a "${ROCM_PATH}/lib/rocblas/library/"*"${HIP_ARCH}"* \
        "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/rocblas/library/"
    for fb in "${ROCM_PATH}/lib/rocblas/library/"*fallback.dat; do
        [[ -e "${fb}" ]] && cp -a "${fb}" "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/rocblas/library/"
    done
else
    echo "[build_deb] Symlinking ROCm runtime libraries to ${ROCM_PATH}/lib..."
    ln -sf "${ROCM_PATH}/lib/rocblas" "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/rocblas"
    for lib in \
        libamdhip64.so.6 \
        libhsa-runtime64.so.1 \
        libamd_comgr.so.2 \
        libhipblas.so.2 \
        librocblas.so.4 \
        librocsolver.so.0 \
        librocsparse.so.1 \
        librocprofiler-register.so.0; do
        if [[ -e "${ROCM_PATH}/lib/${lib}" ]]; then
            ln -sf "${ROCM_PATH}/lib/${lib}" "${STAGE_ROOT}/usr/local/lib/ollama/rocm_v7_2/${lib}"
        fi
    done
fi

# 4. Runtime environment configuration (/etc/ollama/ollama.env)
cat > "${STAGE_ROOT}/etc/ollama/ollama.env" <<'ENVEOF'
# ==============================================================================
# Ollama ROCm (CDNA1 / gfx908) Runtime Configuration
# ==============================================================================

# --- Core Runtime Settings ---
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
LD_LIBRARY_PATH=/usr/local/lib/ollama:/usr/local/lib/ollama/rocm_v7_2:/opt/rocm/lib

# --- Optional Tuning (uncomment to customize) ---
# OLLAMA_HOST=0.0.0.0:11434
# OLLAMA_CONTEXT_LENGTH=65536
# OLLAMA_NUM_PARALLEL=1
# OLLAMA_MAX_LOADED_MODELS=1
# OLLAMA_KEEP_ALIVE=24h
# LLAMA_ARG_FIT_TARGET=256
# LLAMA_ARG_SPEC_DRAFT_P_MIN=0.50
# LLAMA_ARG_CACHE_RAM=8192

# --- AMD Instinct MI100 (gfx908) Kernel Optimizations ---
GGML_HIP_GEMM_AUTOTUNE_GFX908=1
GGML_HIP_GEMM_AUTOTUNE_CACHE=/var/cache/ollama/gfx908-gemm.tsv
GGML_HIP_IQ4_NL_FUSED_GFX908=1
GGML_HIP_DISABLE_GFX908_M2_GATE_FUSION=1
GGML_HIP_FATTN_LONGCTX_GFX908=1
GGML_HIP_FATTN_MMA_HS512=1
ENVEOF

# 5. Non-destructive systemd drop-in & fallback default service unit
cat > "${STAGE_ROOT}/etc/systemd/system/ollama.service.d/rocm-gfx908.conf" <<'DROPEOF'
[Service]
EnvironmentFile=-/etc/ollama/ollama.env
LimitMEMLOCK=infinity
LimitNOFILE=1048576
DROPEOF

cat > "${STAGE_ROOT}/usr/local/share/ollama/ollama.service.default" <<'SVCEOF'
[Unit]
Description=Ollama Service
After=network-online.target

[Service]
ExecStart=/usr/local/bin/ollama serve
User=ollama
Group=ollama
Restart=always
RestartSec=3
Environment="PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
EnvironmentFile=-/etc/ollama/ollama.env
LimitNOFILE=1048576
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
SVCEOF

# 6. Debian package metadata & maintainer scripts
GIT_NAME="$(git -C "${REPO_ROOT}" config user.name 2>/dev/null || echo "Ollama Builder")"
GIT_EMAIL="$(git -C "${REPO_ROOT}" config user.email 2>/dev/null || echo "builder@localhost")"
DEB_MAINTAINER="${DEB_MAINTAINER:-${GIT_NAME} <${GIT_EMAIL}>}"
INSTALLED_KB="$(du -sk "${STAGE_ROOT}" | awk '{print $1}')"

cat > "${STAGE_ROOT}/DEBIAN/control" <<CTLEOF
Package: ${PKG_NAME}
Version: ${VERSION}-${DEB_REVISION}
Section: science
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: ${DEB_MAINTAINER}
Provides: ollama
Conflicts: ollama-gfx908
Replaces: ollama, ollama-gfx908
Description: Ollama local large language model runner (ROCm ${HIP_ARCH})
 Ollama packaged with native ROCm HIP kernels optimized for AMD Instinct MI100
 (CDNA1 / gfx908), including Wave64 Gated DeltaNet recurrent kernels, MFMA
 FlashAttention, fused quantized decode islands, rocBLAS Tensile autotuning,
 HIP Graphs, and GGML_HIP_NO_VMM support.
CTLEOF

cat > "${STAGE_ROOT}/DEBIAN/conffiles" <<'CNFEOF'
/etc/ollama/ollama.env
/etc/systemd/system/ollama.service.d/rocm-gfx908.conf
CNFEOF

cat > "${STAGE_ROOT}/DEBIAN/preinst" <<'PREINSTEOF'
#!/usr/bin/env bash
set -e

if command -v systemctl >/dev/null 2>&1 && [[ -d /run/systemd/system ]]; then
    if systemctl is-active --quiet ollama.service 2>/dev/null; then
        systemctl stop ollama.service || true
    fi
fi

# Remove legacy unversioned stock ROCm directories so discovery uses rocm_v7_2
for old_rocm in /usr/local/lib/ollama/rocm /usr/local/lib/ollama/rocm_v6 /usr/lib/ollama/rocm; do
    if [[ -d "${old_rocm}" ]] && [[ ! -L "${old_rocm}" ]]; then
        rm -rf "${old_rocm}"
    fi
done

exit 0
PREINSTEOF
chmod 0755 "${STAGE_ROOT}/DEBIAN/preinst"

cat > "${STAGE_ROOT}/DEBIAN/postinst" <<'POSTEOF'
#!/usr/bin/env bash
set -e

# Install base systemd unit only if none exists yet (preserves existing service setup)
if [[ ! -f /etc/systemd/system/ollama.service ]] && [[ ! -f /lib/systemd/system/ollama.service ]]; then
    if ! id -u ollama >/dev/null 2>&1; then
        useradd -r -s /bin/false -U -m -d /usr/share/ollama ollama
    fi
    cp /usr/local/share/ollama/ollama.service.default /etc/systemd/system/ollama.service
fi

# Clean up legacy ollama-gfx908 drop-in if migrating from older package name
if [[ -f /etc/systemd/system/ollama.service.d/99-gfx908.conf ]]; then
    rm -f /etc/systemd/system/ollama.service.d/99-gfx908.conf
fi

# Redirect /usr/bin/ollama and /usr/lib/ollama if a prior install used /usr instead of /usr/local
if [[ -f /usr/bin/ollama ]] && [[ ! -L /usr/bin/ollama ]]; then
    mv -f /usr/bin/ollama /usr/bin/ollama.stock.bak
    ln -sf /usr/local/bin/ollama /usr/bin/ollama
fi
if [[ -d /usr/lib/ollama ]] && [[ ! -L /usr/lib/ollama ]]; then
    rm -rf /usr/lib/ollama.stock.bak
    mv -f /usr/lib/ollama /usr/lib/ollama.stock.bak
    ln -sf /usr/local/lib/ollama /usr/lib/ollama
fi

# Ensure autotune cache directory is writable by the service user
mkdir -p /var/cache/ollama
chmod 0777 /var/cache/ollama

if id -u ollama >/dev/null 2>&1; then
    usermod -aG render,video ollama 2>/dev/null || true
fi

ldconfig || true

if command -v systemctl >/dev/null 2>&1 && [[ -d /run/systemd/system ]]; then
    systemctl daemon-reload || true
    systemctl enable ollama.service >/dev/null 2>&1 || true
    systemctl restart ollama.service || true
fi

exit 0
POSTEOF
chmod 0755 "${STAGE_ROOT}/DEBIAN/postinst"

cat > "${STAGE_ROOT}/DEBIAN/prerm" <<'PREEOF'
#!/usr/bin/env bash
set -e
if [[ "$1" == "remove" ]] && command -v systemctl >/dev/null 2>&1 && [[ -d /run/systemd/system ]]; then
    systemctl stop ollama.service || true
fi
exit 0
PREEOF
chmod 0755 "${STAGE_ROOT}/DEBIAN/prerm"

mkdir -p "${DIST_DIR}"
DEB_OUT="${DIST_DIR}/${PKG_NAME}_${VERSION}-${DEB_REVISION}_${DEB_ARCH}.deb"
echo "[build_deb] Building ${DEB_OUT}..."
dpkg-deb --build --root-owner-group -Zzstd "${STAGE_ROOT}" "${DEB_OUT}"

echo "[build_deb] Done: ${DEB_OUT} ($(du -h "${DEB_OUT}" | awk '{print $1}'))"
