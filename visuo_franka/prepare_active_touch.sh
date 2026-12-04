#!/usr/bin/env bash
# Prepare the compiled interface, then read-only preflight. Never send motion.
set -euo pipefail
[[ $# -eq 0 ]] || { echo '用法：prepare_active_touch.sh（仅连接和只读预检）' >&2; exit 2; }
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
results="$task_root/calibration_handoff_20261017/results"
mkdir -p "$results"
exec 8>"$results/.active_touch_prepare.lock"
flock -n 8 || { echo '另一个接口准备程序正在运行。' >&2; exit 3; }
[[ "$(cat /sys/kernel/realtime 2>/dev/null || true)" == 1 ]] || {
  echo '实时内核未生效；未连接机器人。' >&2; exit 4;
}
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要在本机终端验证 sudo，以核验镜像、连接接口并只读预检。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
image=calibration-handoff:active-touch
container=calibration-tactile-panda_2
image_id="$("${docker_cmd[@]}" image inspect "$image" --format '{{.Id}}')"
# No network and no robot devices: verify compiled markers and plugin registration.
"${docker_cmd[@]}" run --rm --network none --entrypoint /bin/bash "$image" -c '
  set -e
  test -f /workspace/calibration_handoff/.control_exception_fix_v1
  test -f /workspace/calibration_handoff/.tactile_press_controller_v1
  test -f /workspace/calibration_handoff/.tactile_press_startup_fix_v2
  source /opt/ros/noetic/setup.bash
  source /workspace/calibration_handoff/devel/setup.bash
  rospack plugins --attrib=plugin controller_interface | grep -q franka_example_controllers
  test -f /workspace/calibration_handoff/devel/lib/libfranka_example_controllers.so
'
if "${docker_cmd[@]}" container inspect "$container" >/dev/null 2>&1; then
  running="$("${docker_cmd[@]}" inspect "$container" --format '{{.State.Running}}')"
  old_image="$("${docker_cmd[@]}" inspect "$container" --format '{{.Image}}')"
  purpose="$("${docker_cmd[@]}" inspect "$container" --format '{{index .Config.Labels "visuo-purpose"}}')"
  if [[ "$running" == true ]]; then
    if [[ "$old_image" != "$image_id" || "$purpose" != tactile-state-only ]]; then
      echo '已有运行中的旧接口；未停止或替换它。请先在终端运行：' >&2
      echo "sudo docker stop $container" >&2
      echo '停止后重新运行本脚本。' >&2
      exit 5
    fi
    echo '复用正在运行的主动触觉镜像接口。'
  else
    stamp="$(date +%Y%m%d_%H%M%S)_$$"
    archive="$results/active_touch_interface_archive_$stamp"
    mkdir "$archive"
    "${docker_cmd[@]}" inspect "$container" >"$archive/container_inspect.json"
    "${docker_cmd[@]}" logs "$container" >"$archive/container.log" 2>&1
    "${docker_cmd[@]}" rename "$container" "${container}-before-active-${stamp}"
    echo "旧停止容器和日志已保留：$archive"
  fi
fi
if ! "${docker_cmd[@]}" container inspect "$container" >/dev/null 2>&1; then
  bash "$task_root/visuo_franka/connect_robot.sh"
fi
"${docker_cmd[@]}" exec "$container" test -f /workspace/calibration_handoff/.tactile_press_controller_v1
echo '接口就绪，开始只读触觉/机器人预检；不会启动运动控制器。'
bash "$task_root/visuo_franka/active_touch.sh"
