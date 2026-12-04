#!/usr/bin/env bash
# Camera on host; ROS read-only subscriber in the existing robot container.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${task_root}/visuo_franka/.camera_deps${PYTHONPATH:+:${PYTHONPATH}}"
camera_only=false
local_ros=false
container_name=calibration-tactile-panda_2
previous=''
for arg in "$@"; do
  [[ "$arg" != --camera-only ]] || camera_only=true
  [[ "$arg" != --ros-source=local ]] || local_ros=true
  if [[ "$previous" == --ros-source && "$arg" == local ]]; then local_ros=true; fi
  if [[ "$previous" == --container ]]; then container_name="$arg"; fi
  if [[ "$arg" == --container=* ]]; then container_name="${arg#--container=}"; fi
  previous="$arg"
done
extra=()
if [[ "$camera_only" == false && "$local_ros" == false && " $* " != *' --help '* && " $* " != *' -h '* ]]; then
  docker_cmd=(docker)
  if ! docker info >/dev/null 2>&1; then
    echo '在本机终端输入 sudo 密码以读取现有 Docker ROS 状态。'
    sudo -v
    docker_cmd=(sudo docker)
    extra+=(--sudo-docker)
  fi
  if [[ "$("${docker_cmd[@]}" inspect -f '{{.State.Running}}' "$container_name")" != true ]]; then
    echo "现有 ROS 容器 $container_name 未运行；请先接通机器人状态接口。" >&2
    exit 2
  fi
fi
exec bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/vision_capture.py" "${extra[@]}" "$@"
