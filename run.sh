#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PACKAGE_DIR"

CANDIDATES=()
[[ -n "${PYTHON_BIN:-}" ]] && CANDIDATES+=("$PYTHON_BIN")
[[ -n "${CONDA_PREFIX:-}" ]] && CANDIDATES+=("$CONDA_PREFIX/bin/python")
CANDIDATES+=(
    "/home/zhy-compute/anaconda3/envs/foundation-raft/bin/python"
    "python3"
)

PYTHON_EXECUTABLE=""
for CANDIDATE in "${CANDIDATES[@]}"; do
    if "$CANDIDATE" -c "import cv2, numpy, open3d, pyorbbecsdk, torch" >/dev/null 2>&1; then
        PYTHON_EXECUTABLE="$CANDIDATE"
        break
    fi
done

if [[ -z "$PYTHON_EXECUTABLE" ]]; then
    echo "The selected Python environment is missing a runtime dependency." >&2
    echo "Activate foundation-raft or set PYTHON_BIN=/path/to/python." >&2
    exit 1
fi

exec "$PYTHON_EXECUTABLE" -B run_live_pointcloud.py "$@"
