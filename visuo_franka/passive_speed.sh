#!/usr/bin/env bash
# Reload only the read-only state publisher. Never starts a motion controller.
set -euo pipefail
if [[ $# -ne 0 ]]; then echo '用法：passive_speed.sh（仅记录5秒静止机器人状态，不发送运动）' >&2; exit 2; fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
results="$task_root/calibration_handoff_20261017/results"
exec 9>"$results/.tactile_probe.lock"
flock -n 9 || { echo '已有触觉或运动任务运行；未更改状态发布器。' >&2; exit 3; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机终端sudo验证，用于只读ROS状态采集。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container=calibration-tactile-panda_2
[[ "$("${docker_cmd[@]}" inspect "$container" --format '{{index .Config.Labels "visuo-purpose"}}')" == tactile-state-only ]] || {
  echo '当前容器不是本项目状态接口，未更改。' >&2; exit 4;
}
name="passive_speed_$(date +%Y%m%d_%H%M%S)_$$"
host="$results/$name"
remote="/workspace/calibration_handoff/results/$name"
mkdir "$host"
mkdir "$host/ros_home"
executor=("${docker_cmd[@]}" exec --user "$(id -u):$(id -g)" --env "ROS_HOME=$remote/ros_home" -i "$container")
echo '仅状态采集：临时请求1000Hz，记录5秒后恢复原频率；不加载运动控制器、不动机械臂或夹爪。'
set +e
"${executor[@]}" /ros_entrypoint.sh python3 -u /workspace/visuo_franka/passive_speed.py --output "$remote"
code=$?
set -e
echo "只读速度记录：$host"
if [[ "$code" -ne 0 ]]; then exit "$code"; fi
bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/passive_speed_review.py" "$host"
