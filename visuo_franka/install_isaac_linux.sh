#!/usr/bin/env bash
# Isaac Sim 5.1 on Ubuntu; run as the desktop user, never with sudo bash.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_CACHE_DIR="${task_root}/.isaac/cache"
mode="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi

case "$mode" in
  driver)
    [[ $# -eq 0 ]] || { echo '用法: install_isaac_linux.sh driver' >&2; exit 2; }
    [[ "$EUID" -ne 0 ]] || { echo '请以普通用户运行脚本，由 sudo 单独安装系统包。' >&2; exit 2; }
    if command -v nvidia-smi >/dev/null && nvidia-smi -L; then
      echo '已有可用 NVIDIA 驱动；先用 check 核对版本。'
      exit 0
    fi
    echo '安装 Ubuntu 官方 NVIDIA 580 开源驱动及当前内核模块；请在本机输入 sudo 密码。'
    echo 'Secure Boot 若要求设置 MOK 密码，请保留该密码供下次启动时注册密钥。'
    sudo -v
    sudo apt-get update
    driver_packages=(nvidia-driver-580-open)
    kernel_package="linux-modules-nvidia-580-open-$(uname -r)"
    if apt-cache show "$kernel_package" >/dev/null 2>&1; then
      driver_packages+=("$kernel_package")
    fi
    sudo apt-get install --no-install-recommends -y "${driver_packages[@]}"
    echo '驱动包已安装。请保存工作、停止机器人程序后自行重启，再运行本脚本 check。'
    ;;
  env)
    [[ $# -le 1 ]] || { echo '用法: install_isaac_linux.sh env [环境绝对路径]' >&2; exit 2; }
    [[ "$EUID" -ne 0 ]] || { echo '环境安装请以普通用户运行。' >&2; exit 2; }
    env_dir="${1:-${task_root}/.isaac/venv}"
    [[ "$env_dir" = /* ]] || { echo '请提供环境绝对路径。' >&2; exit 2; }
    space_parent="$env_dir"
    while [[ ! -e "$space_parent" ]]; do space_parent="$(dirname "$space_parent")"; done
    fs_type="$(stat -f -c %T "$space_parent")"
    case "$fs_type" in
      fuseblk|ntfs*|vfat|msdos|exfat)
        echo "目标文件系统 ${fs_type} 不适合作为本项目 Linux Python 环境；请选择 ext4 等 Linux 文件系统。" >&2
        exit 2 ;;
    esac
    available_kb="$(df -Pk "$space_parent" | awk 'NR==2 {print $4}')"
    # 5.1.0 Linux wheel audit: major components 12.6 GiB unpacked, plus
    # torch/dependencies and installation temporary files. This is a project
    # installation budget, distinct from NVIDIA's 50 GB system recommendation.
    if (( available_kb < 28 * 1024 * 1024 )); then
      echo "尚未下载 Isaac Sim：目标磁盘可用 $((available_kb / 1024 / 1024)) GiB；本项目安装预留至少 28 GiB（官方系统存储要求为 50 GB）。" >&2
      exit 3
    fi
    uv_bin="${task_root}/.isaac-bootstrap/bin/uv"
    if [[ ! -x "$uv_bin" ]]; then
      python3 -m pip install --disable-pip-version-check --no-cache-dir --target "${task_root}/.isaac-bootstrap" uv
    fi
    mkdir -p "${task_root}/.isaac"
    "$uv_bin" python install 3.11 --install-dir "${task_root}/.isaac/python"
    if [[ ! -x "${env_dir}/bin/python" ]]; then
      python_bin="$(UV_PYTHON_INSTALL_DIR="${task_root}/.isaac/python" "$uv_bin" python find --managed-python 3.11)"
      "$uv_bin" venv --seed --python "$python_bin" "$env_dir"
    fi
    "${env_dir}/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,11), "Isaac Sim 5.1 需要 Python 3.11"'
    mkdir -p "${env_dir}/tmp"
    unset PYTHONHOME PYTHONPATH
    export PYTHONNOUSERSITE=1
    TMPDIR="${env_dir}/tmp" "${env_dir}/bin/python" -m pip install --disable-pip-version-check --no-cache-dir \
      'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
    TMPDIR="${env_dir}/tmp" "${env_dir}/bin/python" -m pip install --disable-pip-version-check --no-cache-dir \
      'wheel==0.45.1' 'numpy==1.26.0' 'packaging==23.0' 'scipy==1.15.3' 'trimesh==4.5.1' 'rtree==1.3.0' mesh-to-sdf 'matplotlib==3.10.3' tqdm pyyaml \
      xacro 'opencv-python-headless==4.11.0.86' imageio-ffmpeg
    printf '%s\n' "$env_dir" > "${task_root}/.isaac/environment.path"
    echo '环境安装完成；首次运行 Isaac 时请阅读 NVIDIA 许可条款。'
    bash "${task_root}/visuo_franka/isaac.sh" check
    ;;
  check)
    [[ $# -eq 0 ]] || { echo '用法: install_isaac_linux.sh check' >&2; exit 2; }
    bash "${task_root}/visuo_franka/isaac.sh" check
    ;;
  *) echo '用法: install_isaac_linux.sh {check|driver|env [环境绝对路径]}' >&2; exit 2 ;;
esac
