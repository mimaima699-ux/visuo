#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="${ISAAC_ENV_DIR:-${task_root}/.isaac/venv}"
if [[ -z "${ISAAC_ENV_DIR:-}" && -f "${task_root}/.isaac/environment.path" ]]; then
  IFS= read -r env_dir < "${task_root}/.isaac/environment.path"
fi
mode="${1:-gui}"
if [[ $# -gt 0 ]]; then shift; fi
# Do not mix system/ROS Python packages with Isaac's Python 3.11, including check.
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
if [[ "$mode" = check ]]; then
  driver_ready=0
  df -h "$task_root" "$(dirname "$env_dir")"
  if command -v nvidia-smi >/dev/null; then
    if nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader; then
      driver_ready=1
    fi
  else
    echo 'NVIDIA 驱动尚不可用（没有 nvidia-smi）。'
  fi
  if [[ ! -x "${env_dir}/bin/python" ]]; then
    echo "Python 环境尚未建立：${env_dir}" >&2
    exit 1
  fi
  "${env_dir}/bin/python" - <<'PY'
import importlib.metadata as m
import platform
import sys
print('Python:', sys.version.split()[0], sys.executable)
print('平台:', platform.system(), 'Linux 使用 Vulkan')
try:
    version = m.version('isaacsim')
except m.PackageNotFoundError:
    sys.exit('Isaac Sim 尚未安装；已建立的 Python 环境不等于仿真环境已就绪。')
print('Isaac Sim:', version)
PY
  if [[ "$driver_ready" -ne 1 ]]; then
    echo 'Isaac 软件状态如上；显卡驱动尚未就绪，当前不能启动 GPU 仿真。' >&2
    exit 1
  fi
  exit 0
fi
[[ -x "${env_dir}/bin/python" ]] || { echo '请先运行 install_isaac_linux.sh env 安装环境。' >&2; exit 1; }
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L; then
  echo '请先安装驱动，并在必要时重启后再启动 Isaac Sim。' >&2
  exit 1
fi
# ROS/system PYTHONPATH and .deps must not leak into Isaac's Python 3.11.
mkdir -p "${env_dir}/tmp"
export TMPDIR="${env_dir}/tmp"
export XDG_CACHE_HOME="${env_dir}/runtime-cache"
export CUDA_CACHE_PATH="${env_dir}/runtime-cache/cuda"
export TORCH_HOME="${env_dir}/runtime-cache/torch"
export MPLCONFIGDIR="${env_dir}/runtime-cache/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" "$MPLCONFIGDIR"
cd "${task_root}/visuo_tactile_panda"
case "$mode" in
  gui) exec "${env_dir}/bin/isaacsim" "$@" ;;
  smoke) exec "${env_dir}/bin/python" -m scripts.smoke_isaac --gui --steps 15 "$@" ;;
  mapping) exec "${env_dir}/bin/python" -m scripts.run_contact_mapping_demo --backend isaac --gui --no-video "$@" ;;
  python) exec "${env_dir}/bin/python" "$@" ;;
  *) echo '用法: isaac.sh {check|gui|smoke|mapping|python} [参数...]' >&2; exit 2 ;;
esac
