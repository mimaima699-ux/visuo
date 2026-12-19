#!/usr/bin/env bash
# Default: offline configuration check. Explicit execution only moves the arm.
set -euo pipefail
mode=check
execute=()
path_clear=()
hold_check=()
windowed_speed_guard=()
hold_margin=()
handoff_check=()
translation_check=()
for arg in "$@"; do
  case "$arg" in
    --preflight) [[ "$mode" == check ]] || exit 2; mode=preflight ;;
    --execute) [[ "$mode" == check ]] || exit 2; mode=execute; execute=(--execute) ;;
    --path-clear) path_clear=(--path-clear) ;;
    --hold-check) [[ ${#hold_check[@]} -eq 0 ]] || exit 2; hold_check=(--hold-check) ;;
    --windowed-speed-guard) [[ ${#windowed_speed_guard[@]} -eq 0 ]] || exit 2; windowed_speed_guard=(--windowed-speed-guard) ;;
    --handoff-check) [[ ${#handoff_check[@]} -eq 0 ]] || exit 2; handoff_check=(--handoff-check) ;;
    --hold-margin) [[ ${#hold_margin[@]} -eq 0 ]] || exit 2; hold_margin=(--hold-margin) ;;
    --translation-check) [[ ${#translation_check[@]} -eq 0 ]] || exit 2; translation_check=(--translation-check) ;;
    *) echo '用法：fixed_aperture.sh（离线检查）；--preflight（只读）；--execute --path-clear（固定开口自主平移）；加--hold-check只检查原位保持。' >&2; exit 2 ;;
  esac
done
if [[ ${#handoff_check[@]} -gt 0 && ${#hold_margin[@]} -eq 0 ]]; then
  echo '交接检查只允许独立原位补偿检查；未访问硬件。' >&2; exit 4
fi
if [[ ${#hold_margin[@]} -gt 0 && ( ${#windowed_speed_guard[@]} -eq 0 || ${#hold_check[@]} -eq 0 || ${#translation_check[@]} -gt 0 ) ]]; then
  echo '独立补偿限值只允许--hold-check --windowed-speed-guard。' >&2; exit 4
fi
if [[ ${#translation_check[@]} -gt 0 && ( ${#hold_check[@]} -gt 0 || ${#windowed_speed_guard[@]} -gt 0 ) ]]; then
  echo '平移检查不能与原位保持/窗口速度模式混用；未访问硬件。' >&2; exit 4
fi
if [[ ${#windowed_speed_guard[@]} -gt 0 && ${#hold_check[@]} -eq 0 ]]; then
  echo '窗口速度判据只允许独立--hold-check，不允许自主探索；未访问硬件。' >&2; exit 4
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
results="$task_root/calibration_handoff_20261017/results"
geometry="${VISUO_TACTILE_GEOMETRY:-$results/paxini_vendor_review_20261201/gripper_geometry_draft.json}"
mesh="${VISUO_TACTILE_CAD:-$task_root/pose6d_share/models/cad/zhu_pian.obj}"
hold_proof=()
if [[ ${#translation_check[@]} -gt 0 ]]; then
  proof="${VISUO_TACTILE_HOLD_PROOF:-}"
  [[ -r "$proof" && "$proof" == "$results/"* ]] || { echo '需要结果目录内的VISUO_TACTILE_HOLD_PROOF。' >&2; exit 4; }
  bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/translation_qualification.py" --hold-proof "$proof"
  hold_proof=(--hold-proof "/workspace/calibration_handoff/results/${proof#"$results/"}")
elif [[ ${#hold_check[@]} -eq 0 ]]; then
  bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/fixed_aperture_worker.py" \
    --control "$results/not_created/control" --geometry "$geometry" --mesh "$mesh" --check-only
else
  echo '独立原位保持检查入口；不启动CAD规划器，不发送换点或夹爪命令。'
fi
[[ "$mode" != check ]] || exit 0
if [[ "$mode" == execute && ${#path_clear[@]} -eq 0 ]]; then
  echo '执行需--path-clear确认固定物体、手离开、固定起点半径3mm和整个夹爪/线缆净空间。' >&2; exit 4
fi
if [[ "$mode" == execute && ${#hold_check[@]} -eq 0 && ${#translation_check[@]} -eq 0 ]]; then
  trials=("$results"/translation_check_[0-9]*)
  [[ -r "${trials[-1]}/control/summary.json" ]] || {
    echo '尚无连续空载往返记录；不启动接触探索。' >&2; exit 4;
  }
  bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/translation_qualification.py" \
    --translation-proof "${trials[-1]}/control/summary.json"
fi
baseline="${VISUO_TACTILE_BASELINE:-}"
[[ -r "$baseline" ]] || { echo '需要VISUO_TACTILE_BASELINE指定本轮有效空载基线。' >&2; exit 4; }
module_map=()
if [[ -n "${VISUO_TACTILE_MODULE_MAP:-}" ]]; then
  [[ -r "$VISUO_TACTILE_MODULE_MAP" ]] || exit 4
  module_map=(--module-map "$VISUO_TACTILE_MODULE_MAP")
fi
[[ "$(cat /sys/kernel/realtime 2>/dev/null || true)" == 1 ]] || { echo '需要实时内核。' >&2; exit 4; }
exec 9>"$results/.tactile_probe.lock"
flock -n 9 || { echo '已有触觉或运动任务运行。' >&2; exit 3; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机终端sudo验证以访问ROS状态接口。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container=calibration-tactile-panda_2
markers=(.tactile_press_startup_fix_v2 .gripper_feedback_fresh_v1 .tactile_press_trip_diagnostics_v3 .tactile_press_rt_trace_v4 .tactile_press_static_hold_v5)
[[ ${#windowed_speed_guard[@]} -eq 0 && ${#translation_check[@]} -eq 0 ]] || markers+=(.tactile_press_windowed_hold_v6)
if [[ "$mode" == execute && ${#hold_check[@]} -eq 0 && ${#translation_check[@]} -eq 0 ]]; then
  markers+=(.tactile_hold_review_v7 .tactile_press_windowed_hold_v6)
fi
[[ ${#handoff_check[@]} -eq 0 ]] || markers+=(.tactile_handoff_v10)
[[ ${#hold_margin[@]} -eq 0 ]] || markers+=(.tactile_stationary_margin_v8)
for marker in "${markers[@]}"; do
  "${docker_cmd[@]}" exec "$container" test -f "/workspace/calibration_handoff/$marker" || {
    echo '当前接口缺少实时控制器、反馈或详细诊断补丁；先运行repair_fixed_aperture_rt.sh。' >&2; exit 4;
  }
done
prefix=fixed_aperture
[[ ${#hold_check[@]} -eq 0 ]] || prefix=hold_check
[[ ${#translation_check[@]} -eq 0 ]] || prefix=translation_check
name="${prefix}_$(date +%Y%m%d_%H%M%S)_$$"
host="$results/$name"
remote="/workspace/calibration_handoff/results/$name"
mkdir "$host"
mkdir "$host/ros_home"
# Both the host planner and the ROS executor write beneath this bind mount.
# A root executor would create control/ as root:0755 and block the planner.
run_uid="$(id -u)"
run_gid="$(id -g)"
review_env=()
if [[ "$mode" == preflight && -n "${VISUO_HOLD_REVIEW_ARCHIVE:-}" ]]; then
  review_env=(--env "VISUO_HOLD_REVIEW_ARCHIVE=$VISUO_HOLD_REVIEW_ARCHIVE")
fi
executor=("${docker_cmd[@]}" exec --user "$run_uid:$run_gid"
  --env "ROS_HOME=$remote/ros_home" "${review_env[@]}" -i "$container")
"${executor[@]}" python3 -u /workspace/visuo_franka/fixed_aperture_storage.py \
  container "$remote" "$run_uid" "$run_gid"
bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/fixed_aperture_storage.py" \
  host "$host"
capture_pid=''
worker_pid=''
cleanup() {
  for pid in "$capture_pid" "$worker_pid"; do
    if [[ -n "$pid" ]]; then
      kill -TERM "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if [[ ${#hold_check[@]} -eq 0 && ${#translation_check[@]} -eq 0 ]]; then
  timeout --signal=TERM --kill-after=3s 660s bash "$task_root/visuo_franka/python.sh" \
    "$task_root/visuo_franka/fixed_aperture_worker.py" --control "$host/control" \
    --geometry "$geometry" --mesh "$mesh" >"$host/planner.log" 2>&1 &
  worker_pid=$!
  for ((n=0; n<100; n++)); do
    kill -0 "$worker_pid" 2>/dev/null || { cat "$host/planner.log"; exit 5; }
    [[ -r "$host/fixed_aperture/ready.json" ]] && break
    sleep .1
  done
  [[ -r "$host/fixed_aperture/ready.json" ]] || { cat "$host/planner.log"; exit 5; }
fi
timeout --signal=TERM --kill-after=3s 660s bash "$task_root/visuo_franka/python.sh" \
  "$task_root/visuo_franka/tactile_capture.py" --port /dev/ttyACM0 --contact-on-n .3 \
  --patch-safety --bilateral-contact "${module_map[@]}" --baseline-from "$baseline" \
  --robot-state "$host/robot_latest.json" --output "$host/tactile" >"$host/capture.log" 2>&1 &
capture_pid=$!
ready=false
for ((n=0; n<100; n++)); do
  kill -0 "$capture_pid" 2>/dev/null || { cat "$host/capture.log"; exit 5; }
  if bash "$task_root/visuo_franka/python.sh" - "$host/tactile/latest.json" <<'PY'
import sys,time
from tactile_core import read_tactile
from close_patch_policy import checked_packet,checked_pressure_target
try:
    p=read_tactile(sys.argv[1]);checked_packet(p,time.monotonic(),p['session_id']);checked_pressure_target(p,contact=True)
except (OSError,KeyError,ValueError,RuntimeError,TypeError):
    raise SystemExit(1)
PY
  then ready=true; break; fi
  sleep .1
done
[[ "$ready" == true ]] || { cat "$host/capture.log"; exit 5; }
set +e
"${executor[@]}" /ros_entrypoint.sh \
  python3 -u /workspace/visuo_franka/fixed_aperture_run.py \
  --tactile "$remote/tactile/latest.json" --robot-state "$remote/robot_latest.json" \
  --output "$remote/control" "${execute[@]}" "${path_clear[@]}" "${hold_check[@]}" "${windowed_speed_guard[@]}" "${hold_margin[@]}" "${handoff_check[@]}" "${translation_check[@]}" "${hold_proof[@]}"
code=$?
set -e
if [[ "$code" -ne 0 ]]; then
  "${docker_cmd[@]}" logs --tail 120 "$container" >"$host/driver_tail.log" 2>&1 || true
fi
if [[ ${#translation_check[@]} -gt 0 ]]; then
  echo "空载平移检查数据：$host"
elif [[ ${#hold_check[@]} -eq 0 ]]; then
  echo "固定开口自主探索数据：$host"
else
  echo "原位保持检查数据：$host"
fi
exit "$code"
