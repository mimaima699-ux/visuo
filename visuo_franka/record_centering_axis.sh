#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$#" -ne 0 ]]; then
  echo "用法: bash $0；只读交互记录，不接受 --execute。" >&2
  exit 2
fi
results="${task_root}/calibration_handoff_20261017/results"
mkdir -p "$results"
exec 9>"${results}/.tactile_probe.lock"
if ! flock -n 9; then
  echo '已有探测/张开/记录脚本运行。' >&2
  exit 3
fi
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机终端 sudo 验证。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container_name='calibration-tactile-panda_2'
run_name="centering_axis_$(date +%Y%m%d_%H%M%S)_$$.json"
echo "只读方向记录；结果：${results}/${run_name}"
"${docker_cmd[@]}" exec -i "$container_name" /ros_entrypoint.sh \
  python3 -u /workspace/visuo_franka/record_centering_axis.py --target real --arm-id panda_2 \
  --output "/workspace/calibration_handoff/results/${run_name}"
