#!/usr/bin/env bash
# Backwards-compatible wrapper delegating to standardized scripts/build-deb.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/build-deb.sh" "$@"
