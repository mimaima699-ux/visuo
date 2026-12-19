#!/usr/bin/env bash
# Build detailed RT diagnostics, replace only an idle state interface, preflight.
# Default never starts a motion controller. --execute --path-clear opts into
# the existing bounded fixed-aperture trial after successful preflight.
set -euo pipefail
execute=false
path_clear=false
preflight=--fixed-aperture-preflight
for arg in "$@"; do
  case "$arg" in
    --execute) execute=true ;;
    --path-clear) path_clear=true ;;
    --hold-margin-preflight|--handoff-preflight) preflight="$arg" ;;
    *) echo '用法：repair_fixed_aperture_rt.sh [--execute --path-clear]；默认只编译、更新空闲状态接口和只读预检。' >&2; exit 2 ;;
  esac
done
if [[ "$preflight" != --fixed-aperture-preflight && ( "$execute" == true || "$path_clear" == true || -z "${VISUO_HOLD_REVIEW_ARCHIVE:-}" ) ]]; then
  echo '独立补偿限值更新仅支持指定本轮基线和历史记录的只读复核。' >&2; exit 4
fi
if [[ "$execute" == true && "$path_clear" != true ]]; then
  echo '进入实机动作需要--execute --path-clear；未访问Docker。' >&2; exit 4
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
results="$task_root/calibration_handoff_20261017/results"
session="$results/tactile_reconnect_20261215_140923"
export VISUO_TACTILE_BASELINE="$session/formal/tactile/baseline.json"
if [[ -n "${VISUO_HOLD_REVIEW_ARCHIVE:-}" ]]; then
  [[ "$execute" == false ]] || { echo '模型复核不接受运动参数。' >&2; exit 4; }
  export VISUO_TACTILE_BASELINE="${VISUO_HOLD_REVIEW_BASELINE:?缺少本轮空载基线}"
  [[ -r "$VISUO_TACTILE_BASELINE" ]] || exit 4
fi
export VISUO_TACTILE_MODULE_MAP="$session/module_map.json"
export VISUO_TACTILE_GEOMETRY="$results/mount_registration_20261215_095548/gripper_geometry_measured.json"
exec 9>"$results/.tactile_probe.lock"
flock -n 9 || { echo '已有触觉或运动任务运行；未编译或更换接口。' >&2; exit 3; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机sudo验证，用于编译及更新空闲状态接口；本入口不运动。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container=calibration-tactile-panda_2
require_idle_interface() {
  if ! "${docker_cmd[@]}" container inspect "$container" >/dev/null 2>&1; then return; fi
  if [[ "$("${docker_cmd[@]}" inspect "$container" --format '{{.State.Running}}')" != true ]]; then return; fi
  [[ "$("${docker_cmd[@]}" inspect "$container" --format '{{index .Config.Labels "visuo-purpose"}}')" == tactile-state-only ]] || {
    echo '现有容器不是本项目状态接口；未停止。' >&2; return 4;
  }
  if [[ "$preflight" == --handoff-preflight ]]; then
    timeout 20s "${docker_cmd[@]}" exec "$container" /ros_entrypoint.sh python3 \
      /workspace/visuo_franka/check_state_interface.py --before-reconnect
    return
  fi
  "${docker_cmd[@]}" exec -i "$container" /ros_entrypoint.sh python3 - <<'PY'
import rospy
from controller_manager_msgs.srv import ListControllers
rospy.init_node('visuo_rt_repair_idle_check', anonymous=True)
service='/panda_2/controller_manager/list_controllers'
rospy.wait_for_service(service,timeout=5.)
active=[c.name for c in rospy.ServiceProxy(service,ListControllers)().controller
        if c.state=='running' and c.name!='franka_state_controller']
if active:
    raise SystemExit('机械臂运动控制器仍运行，拒绝更换接口：'+str(active))
PY
}
require_idle_interface
bash "$task_root/visuo_franka/build_active_touch.sh"
"${docker_cmd[@]}" run --rm --network none --entrypoint /bin/bash calibration-handoff:active-touch -c \
  'test -f /workspace/calibration_handoff/.tactile_press_static_hold_v5 && test -f /workspace/calibration_handoff/.tactile_hold_review_v7'
if [[ "$preflight" == --handoff-preflight ]]; then
  "${docker_cmd[@]}" run --rm --network none --entrypoint /bin/bash calibration-handoff:active-touch -c \
    'test -f /workspace/calibration_handoff/.tactile_handoff_v10'
fi
# Recheck after compilation so another controller cannot be silently stopped.
require_idle_interface
if "${docker_cmd[@]}" container inspect "$container" >/dev/null 2>&1 &&
   [[ "$("${docker_cmd[@]}" inspect "$container" --format '{{.State.Running}}')" == true ]]; then
  "${docker_cmd[@]}" stop "$container"
fi
flock -u 9
exec 9>&-
# Preparation preserves the old stopped container and logs, and reconnects state only.
bash "$task_root/visuo_franka/prepare_active_touch.sh" "$preflight"
echo '诊断控制器已更新并完成只读预检；未发送运动。下一步按最新实验记录选择专用入口。'
if [[ "$execute" == true ]]; then
  echo '按--execute --path-clear进入固定开口实机试验，开始时重新核对新鲜反馈。'
  exec bash "$session/run_fixed_aperture.sh" --execute --path-clear
fi
