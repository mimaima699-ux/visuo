#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$#" -gt 1 || ( "$#" -eq 1 && "$1" != --execute ) ]]; then
  echo "用法: bash $0 [--execute]；默认只读预检。" >&2
  exit 2
fi
results="${task_root}/calibration_handoff_20261017/results"
mkdir -p "$results"
exec 9>"${results}/.tactile_probe.lock"
if ! flock -n 9; then
  echo '已有探测、夹爪或记录脚本运行，请先停止。' >&2
  exit 3
fi
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要在本机终端输入 sudo 密码。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container='calibration-tactile-panda_2'
if [[ "$("${docker_cmd[@]}" inspect --format '{{.State.Running}}' "$container")" != true ]]; then
  echo '03 号机器人接口容器未运行。' >&2
  exit 3
fi
run_name="return_home_$(date +%Y%m%d_%H%M%S)_$$"
echo "03 号回位；日志：${results}/${run_name}"
if "${docker_cmd[@]}" exec "$container" /ros_entrypoint.sh \
  python3 -u /workspace/visuo_franka/return_home.py \
  --output "/workspace/calibration_handoff/results/${run_name}" "$@"; then
  exit 0
else
  result=$?
  # Capture the control-process error immediately, even if ROS has shut down.
  "${docker_cmd[@]}" logs --tail 160 "$container" >"${results}/${run_name}_container.log" 2>&1 || true
  "${docker_cmd[@]}" inspect --format '{{json .State}}' "$container" >"${results}/${run_name}_container_state.json" 2>&1 || true
  echo "本次失败；容器诊断已保存：${results}/${run_name}_container.log" >&2
  exit "$result"
fi
