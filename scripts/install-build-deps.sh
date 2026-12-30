#!/usr/bin/env bash
# ==============================================================================
# Idempotently install Debian/Ubuntu build prerequisites for compiling Ollama
# and building self-contained .deb packages (CPU + optional AMD ROCm 10.2 SDK).
#
# Usage:
#   ./scripts/install-build-deps.sh [--with-rocm] [--arch gfx908] [--go-version 1.26.11]
# ==============================================================================
set -euo pipefail

WITH_ROCM=0
GO_VERSION="${GO_VERSION:-1.26.11}"
ROCM_SERIES="${ROCM_SERIES:-10.2}"
HIP_ARCH="${HIP_ARCH:-gfx908}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-rocm)    WITH_ROCM=1; shift ;;
        --arch)         HIP_ARCH="$2"; shift 2 ;;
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
    libncurses-dev
    libnuma-dev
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
    "${SUDO[@]}" apt-get clean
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

detect_rocm_distro_slug() {
    local id="" ver=""
    if [[ -r /etc/os-release ]]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        id="${ID:-}"
        ver="${VERSION_ID:-}"
    fi
    case "${id}:${ver}" in
        ubuntu:22.04*) echo "ubuntu2204" ;;
        ubuntu:24.04*) echo "ubuntu2404" ;;
        ubuntu:26.04*) echo "ubuntu2604" ;;
        debian:12*)    echo "debian12" ;;
        debian:13*)    echo "debian13" ;;
        *)             echo "ubuntu2404" ;;
    esac
}

if [[ "${WITH_ROCM}" -eq 1 ]]; then
    ROCM_PKGS=(
        "amdrocm-base${ROCM_SERIES}"
        "amdrocm-runtime-dev${ROCM_SERIES}"
        "amdrocm-blas-dev${ROCM_SERIES}"
        "amdrocm-rccl-dev${ROCM_SERIES}"
    )
    IFS=';,' read -r -a ARCH_LIST <<< "${HIP_ARCH}"
    for raw_arch in "${ARCH_LIST[@]}"; do
        arch_base="${raw_arch%%:*}"
        arch_base="${arch_base//[[:space:]]/}"
        if [[ -n "${arch_base}" ]]; then
            ROCM_PKGS+=(
                "amdrocm-blas${ROCM_SERIES}-${arch_base}"
                "amdrocm-rccl${ROCM_SERIES}-${arch_base}"
            )
        fi
    done

    MISSING_ROCM=()
    for pkg in "${ROCM_PKGS[@]}"; do
        if ! dpkg-query -W -f='${Status}' "${pkg}" 2>/dev/null | grep -q "install ok installed"; then
            MISSING_ROCM+=("${pkg}")
        fi
    done

    if [[ "${#MISSING_ROCM[@]}" -gt 0 ]]; then
        ROCM_SLUG="$(detect_rocm_distro_slug)"
        echo "[install-build-deps] Configuring AMD ROCm ${ROCM_SERIES} (${ROCM_SLUG}) APT repository (Pin-Priority 600)..."
        "${SUDO[@]}" install -d -m 0755 /etc/apt/keyrings /etc/apt/preferences.d
        TMP_KEY="$(mktemp)"
        curl -fsSL https://stable.repo.amd.com/rocm/gpg/packages.gpg | gpg --dearmor > "${TMP_KEY}"
        "${SUDO[@]}" install -m 0644 "${TMP_KEY}" /etc/apt/keyrings/amdrocm.gpg
        rm -f "${TMP_KEY}"
        echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] https://stable.repo.amd.com/rocm/core/packages/${ROCM_SLUG} stable main" \
            | "${SUDO[@]}" tee /etc/apt/sources.list.d/amdrocm.list >/dev/null
        printf 'Package: *\nPin: origin "stable.repo.amd.com"\nPin-Priority: 600\n' \
            | "${SUDO[@]}" tee /etc/apt/preferences.d/amdrocm-pin-600 >/dev/null
        "${SUDO[@]}" apt-get update -qq
        "${SUDO[@]}" apt-get install -y --no-install-recommends "${MISSING_ROCM[@]}"
        "${SUDO[@]}" apt-get clean
    fi

    # Expose standard /opt/rocm/{bin,include,lib,llvm,...} convenience symlinks into core-<series>
    if [[ -d "/opt/rocm/core-${ROCM_SERIES}" && ! -L /opt/rocm ]]; then
        for sub in .info .kpack amdgcn bin include lib libexec llvm share; do
            if [[ -e "/opt/rocm/core-${ROCM_SERIES}/${sub}" && ! -e "/opt/rocm/${sub}" ]]; then
                "${SUDO[@]}" ln -s "core-${ROCM_SERIES}/${sub}" "/opt/rocm/${sub}"
            fi
        done
    fi
fi

echo "[install-build-deps] All build dependencies ready."
