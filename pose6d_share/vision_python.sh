#!/usr/bin/env bash
# Dedicated Python 3.11 environment; do not inherit ROS/Isaac PYTHONPATH.
set -euo pipefail
vision_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
vision_python="${vision_root}/.venv/bin/python"
[[ -x "$vision_python" ]] || { echo '视觉环境未安装。' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export YOLO_CONFIG_DIR="${vision_root}/runtime/config"
export MPLCONFIGDIR="${vision_root}/runtime/matplotlib"
export CUDA_CACHE_PATH="${vision_root}/runtime/cuda-cache"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
exec "$vision_python" "$@"
