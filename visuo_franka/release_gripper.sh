#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$#" -gt 1 || ( "$#" -eq 1 && "$1" != --execute ) ]]; then
  echo "用法: bash $0 [--execute]；默认只预检。" >&2
  exit 2
fi
results="${task_root}/calibration_handoff_20261017/results"
mkdir -p "$results"
exec 9>"${results}/.tactile_probe.lock"
if ! flock -n 9; then
  echo '已有触觉探测/张开脚本运行，本次不启动。' >&2
  exit 3
fi
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机终端 sudo 验证。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container_name='calibration-tactile-panda_2'
if [[ "$("${docker_cmd[@]}" inspect --format '{{.State.Running}}' "$container_name")" != true ]]; then
  echo '机器人接口容器未运行。' >&2
  exit 3
fi
run_name="release_$(date +%Y%m%d_%H%M%S)_$$.jsonl"
echo '仅张开总开口最多 5mm；机械臂保持不动，不建立触觉零点。'
echo "日志：${results}/${run_name}（实际执行时创建）"
"${docker_cmd[@]}" exec "$container_name" /ros_entrypoint.sh \
  timeout --signal=TERM --kill-after=5s 30s \
  python3 /workspace/visuo_franka/release_gripper.py --target real --arm-id panda_2 \
  --output "/workspace/calibration_handoff/results/${run_name}" "$@"
