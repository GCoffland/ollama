#!/usr/bin/env bash
# ==============================================================================
# Idempotently install Debian/Ubuntu build prerequisites for compiling Ollama
# and building self-contained .deb packages (CPU + optional AMD ROCm 6.2 SDK).
#
# Usage:
#   ./scripts/install-build-deps.sh [--with-rocm] [--go-version 1.26.11]
# ==============================================================================
set -euo pipefail

WITH_ROCM=0
GO_VERSION="${GO_VERSION:-1.26.11}"
ROCM_APT_VERSION="${ROCM_APT_VERSION:-6.2.4}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-rocm)    WITH_ROCM=1; shift ;;
        --go-version)   GO_VERSION="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

SUDO=()
if [[ "$(id -u)" -ne 0 ]]; then
    SUDO=(sudo env DEBIAN_FRONTEND=noninteractive)
else
    export DEBIAN_FRONTEND=noninteractive
fi

BASE_PKGS=(
    apt-utils
    binutils
    build-essential
    ca-certificates
    cmake
    curl
    dpkg-dev
    file
    git
    gnupg
    libdrm-dev
    libelf-dev
    libnuma-dev
    libtinfo-dev
    ninja-build
    perl
    pkg-config
    xz-utils
    zlib1g-dev
)

if [[ -f /etc/os-release ]] && grep -q 'VERSION_ID="24.04"' /etc/os-release; then
    BASE_PKGS+=(g++-13 libstdc++-13-dev)
elif apt-cache show g++-13 >/dev/null 2>&1; then
    BASE_PKGS+=(g++-13 libstdc++-13-dev)
elif [[ -d /usr/lib/gcc/x86_64-linux-gnu/14 ]]; then
    BASE_PKGS+=(libstdc++-14-dev)
fi

MISSING_PKGS=()
for pkg in "${BASE_PKGS[@]}"; do
    if ! dpkg-query -W -f='${Status}' "${pkg}" 2>/dev/null | grep -q "install ok installed"; then
        MISSING_PKGS+=("${pkg}")
    fi
done

if [[ "${#MISSING_PKGS[@]}" -gt 0 ]]; then
    echo "[install-build-deps] Installing missing APT build packages: ${MISSING_PKGS[*]}"
    "${SUDO[@]}" apt-get update -qq
    "${SUDO[@]}" apt-get install -y --no-install-recommends "${MISSING_PKGS[@]}"
fi

# Install Go toolchain if missing or older than required major.minor
NEED_GO=1
if command -v go >/dev/null 2>&1; then
    CUR_GO="$(go env GOVERSION 2>/dev/null | sed 's/^go//')"
    if dpkg --compare-versions "${CUR_GO:-0}" ge "${GO_VERSION}"; then
        NEED_GO=0
    fi
elif [[ -x /usr/local/go/bin/go ]]; then
    CUR_GO="$(/usr/local/go/bin/go env GOVERSION 2>/dev/null | sed 's/^go//')"
    if dpkg --compare-versions "${CUR_GO:-0}" ge "${GO_VERSION}"; then
        NEED_GO=0
    fi
fi

if [[ "${NEED_GO}" -eq 1 ]]; then
    DEB_ARCH="$(dpkg --print-architecture)"
    case "${DEB_ARCH}" in
        amd64|arm64) GO_ARCH="${DEB_ARCH}" ;;
        *) echo "ERROR: Unsupported architecture for Go tarball: ${DEB_ARCH}" >&2; exit 1 ;;
    esac
    TMP_TAR="$(mktemp "/tmp/go${GO_VERSION}.XXXXXX.tar.gz")"
    trap 'rm -f "${TMP_TAR}"' EXIT
    echo "[install-build-deps] Downloading Go ${GO_VERSION} (${GO_ARCH})..."
    curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-${GO_ARCH}.tar.gz" -o "${TMP_TAR}"
    "${SUDO[@]}" rm -rf /usr/local/go
    "${SUDO[@]}" tar -C /usr/local -xzf "${TMP_TAR}"
    "${SUDO[@]}" ln -sf /usr/local/go/bin/go /usr/local/bin/go
    "${SUDO[@]}" ln -sf /usr/local/go/bin/gofmt /usr/local/bin/gofmt
    rm -f "${TMP_TAR}"
    trap - EXIT
fi

if [[ "${WITH_ROCM}" -eq 1 ]]; then
    ROCM_PKGS=(
        comgr
        hip-dev
        hip-runtime-amd
        hipblas-dev
        hipblaslt-dev
        hipcc
        hipcub-dev
        hiprand-dev
        hipsparse-dev
        hsa-rocr-dev
        rccl
        rccl-dev
        rocblas-dev
        rocm-core
        rocm-device-libs
        rocm-llvm
        rocm-smi-lib
        rocprim-dev
        rocprofiler-register
        rocrand-dev
        rocsolver-dev
        rocsparse-dev
        rocthrust-dev
    )
    MISSING_ROCM=()
    for pkg in "${ROCM_PKGS[@]}"; do
        if ! dpkg-query -W -f='${Status}\t${Version}' "${pkg}" 2>/dev/null | grep -q "install ok installed.*60204"; then
            MISSING_ROCM+=("${pkg}")
        fi
    done
    if [[ "${#MISSING_ROCM[@]}" -gt 0 ]]; then
        echo "[install-build-deps] Configuring AMD ROCm ${ROCM_APT_VERSION} APT repository (Pin-Priority 600)..."
        "${SUDO[@]}" install -d -m 0755 /etc/apt/keyrings /etc/apt/preferences.d
        TMP_KEY="$(mktemp)"
        curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor > "${TMP_KEY}"
        "${SUDO[@]}" install -m 0644 "${TMP_KEY}" /etc/apt/keyrings/rocm.gpg
        rm -f "${TMP_KEY}"
        echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${ROCM_APT_VERSION} jammy main" \
            | "${SUDO[@]}" tee /etc/apt/sources.list.d/rocm.list >/dev/null
        printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
            | "${SUDO[@]}" tee /etc/apt/preferences.d/rocm-pin-600 >/dev/null
        "${SUDO[@]}" apt-get update -qq
        "${SUDO[@]}" apt-get install -y --allow-downgrades --no-install-recommends "${MISSING_ROCM[@]}"
    fi
fi

echo "[install-build-deps] All build dependencies ready."
