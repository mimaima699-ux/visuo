#!/usr/bin/env bash
# Build only; never stop containers, switch kernels or connect the robot.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '在本机终端验证 sudo，用于编译专用主动触觉控制器。'
  sudo -v
  docker_cmd=(sudo docker)
fi
"${docker_cmd[@]}" build --network=host \
  -f "$task_root/calibration_handoff_20261017/docker/active_touch.Dockerfile" \
  -t calibration-handoff:active-touch "$task_root/calibration_handoff_20261017"
echo '镜像已编译；没有连接机器人或发送运动。'
echo '确认实时内核生效后，再连接新镜像并运行只读预检。'
