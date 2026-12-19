#!/usr/bin/env bash
# Prepare the compiled interface, then read-only preflight. Never send motion.
set -euo pipefail
preflight=active_touch.sh
preflight_args=()
reconnect=false
if [[ $# -eq 1 && ( "$1" == --hold-margin-preflight || "$1" == --handoff-preflight ) ]]; then
  preflight=fixed_aperture.sh
  preflight_args=(--preflight --hold-check --windowed-speed-guard --hold-margin)
  [[ "$1" != --handoff-preflight ]] || preflight_args+=(--handoff-check)
elif [[ $# -eq 1 && "$1" == --reconnect-fixed-aperture-preflight ]]; then
  reconnect=true
  preflight=fixed_aperture.sh
  preflight_args=(--preflight)
elif [[ $# -eq 1 && "$1" == --fixed-aperture-preflight ]]; then
  preflight=fixed_aperture.sh
  preflight_args=(--preflight)
elif [[ $# -ge 1 && "$1" == --scan-preflight ]]; then
  preflight=tactile_scan.sh
  shift
  for arg in "$@"; do
    case "$arg" in
      --single-site|--continuous-close|--press-to-force|--bilateral-pressure|--bilateral-contact|--relative-unload) preflight_args+=("$arg") ;;
      *) echo '扫描准备仅允许只读预检参数，不接受--execute。' >&2; exit 2 ;;
    esac
  done
elif [[ $# -ne 0 ]]; then
  echo '用法：prepare_active_touch.sh [--fixed-aperture-preflight | --scan-preflight [--single-site --continuous-close --press-to-force [--bilateral-pressure] --relative-unload]]（仅连接和只读预检）' >&2
  exit 2
fi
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
  test -f /workspace/calibration_handoff/.gripper_feedback_fresh_v1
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
    id="$("${docker_cmd[@]}" inspect "$container" --format '{{.Id}}')"
    started="$("${docker_cmd[@]}" inspect "$id" --format '{{.State.StartedAt}}')"
    blocked="$("${docker_cmd[@]}" logs --since "$started" "$id" 2>&1 | awk '/Franka state read failed; control blocked|Franka control infrastructure failed/ {last=$0} END {print last}')"
    if [[ -n "$blocked" ]]; then
      echo "旧驱动本次启动后已锁定控制：$blocked" >&2
      if [[ "$reconnect" != true ]]; then
        echo '不能复用。请在现场确认停稳、无其他任务后，用本轮 start.sh --reconnect 仅重连及只读预检。' >&2
        exit 5
      fi
      exec 9>"$results/.tactile_probe.lock"
      flock -n 9 || { echo '已有触觉或运动任务，未更换接口。' >&2; exit 3; }
      timeout 20s "${docker_cmd[@]}" exec "$id" /ros_entrypoint.sh python3 /workspace/visuo_franka/check_state_interface.py --before-reconnect
      [[ "$("${docker_cmd[@]}" inspect "$container" --format '{{.Id}}')" == "$id" &&
         "$("${docker_cmd[@]}" inspect "$id" --format '{{.State.StartedAt}}')" == "$started" ]] || exit 5
      "${docker_cmd[@]}" stop "$id"
      running=false
    else
      echo '正在核验已有接口的实机反馈。'
    fi
  fi
  if [[ "$running" != true ]]; then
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
if ! timeout 28s "${docker_cmd[@]}" exec "$container" /ros_entrypoint.sh python3 /workspace/visuo_franka/check_state_interface.py; then
  "${docker_cmd[@]}" logs --tail 10 "$container" >&2 || true
  echo '机器人或夹爪反馈未通过检查；未启动触觉或运动。请核对 Desk 的 FCI 状态。' >&2
  exit 5
fi
if [[ "$reconnect" == true ]]; then exec 9>&-; fi
echo '接口反馈已核验，开始只读触觉/机器人预检；不会启动运动控制器。'
bash "$task_root/visuo_franka/$preflight" "${preflight_args[@]}"
