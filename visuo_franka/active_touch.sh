#!/usr/bin/env bash
# Bounded arm pressure probe; default preflight, --execute requests real motion.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --execute ) ]]; then
  echo '用法：active_touch.sh [--execute]；默认只预检。' >&2
  exit 2
fi
execute=()
[[ $# -eq 0 ]] || execute=(--execute)
results="$task_root/calibration_handoff_20261017/results"
mkdir -p "$results"
baseline="${VISUO_TACTILE_BASELINE:-$results/tactile_powercycle_response_20261203_01/baseline.json}"
[[ -r "$baseline" ]] || { echo "缺少指定空载基线：$baseline" >&2; exit 4; }
exec 9>"$results/.tactile_probe.lock"
flock -n 9 || { echo '已有夹爪/运动程序运行。' >&2; exit 3; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '在本机终端验证 sudo，用于ROS预检和主动触觉程序。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container_name=calibration-tactile-panda_2
if [[ ${#execute[@]} -gt 0 ]]; then
  if [[ "$(cat /sys/kernel/realtime 2>/dev/null || true)" != 1 ]]; then
    echo '当前不是实时内核；没有启动运动。已有5.15.0-1032-realtime，请重启时在GRUB选择它。' >&2
    exit 4
  fi
  "${docker_cmd[@]}" exec "$container_name" test -f /workspace/calibration_handoff/.tactile_press_startup_fix_v2 || {
    echo '当前容器缺少首周期启动修复，请运行 build_active_touch.sh；停止旧接口后运行 prepare_active_touch.sh。' >&2
    exit 4
  }
fi
session="active_touch_$(date +%Y%m%d_%H%M%S)_$$"
host_dir="$results/$session"
container_dir="/workspace/calibration_handoff/results/$session"
mkdir "$host_dir"
capture_pid=''
cleanup() {
  if [[ -n "$capture_pid" ]]; then kill -TERM "$capture_pid" 2>/dev/null || true; wait "$capture_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo '沿用已确认的空载基线，不把当前接触归零；若重新上电或改过安装，须先重做空载基线。'
echo "本轮使用基线：$baseline"
timeout --signal=TERM --kill-after=3s 90s bash "$task_root/visuo_franka/python.sh" \
  "$task_root/visuo_franka/tactile_capture.py" --port /dev/ttyACM0 --contact-on-n .3 \
  --baseline-from "$baseline" --robot-state "$host_dir/robot_latest.json" \
  --output "$host_dir/tactile" >"$host_dir/capture.log" 2>&1 &
capture_pid=$!
for ((attempt=0; attempt<80; attempt++)); do
  [[ ! -f "$host_dir/tactile/baseline.json" ]] || break
  if ! kill -0 "$capture_pid" 2>/dev/null; then cat "$host_dir/capture.log"; exit 5; fi
  sleep .1
done
[[ -f "$host_dir/tactile/baseline.json" ]] || { cat "$host_dir/capture.log"; exit 5; }
set +e
"${docker_cmd[@]}" exec -i "$container_name" /ros_entrypoint.sh \
  python3 -u /workspace/visuo_franka/active_touch.py \
  --tactile "$container_dir/tactile/latest.json" --robot-state "$container_dir/robot_latest.json" \
  --output "$container_dir/control" "${execute[@]}"
control_code=$?
set -e
if [[ "$control_code" -ne 0 ]]; then
  "${docker_cmd[@]}" logs --tail 160 "$container_name" >"$host_dir/driver_tail.log" 2>&1 || true
fi
cleanup
capture_pid=''
if [[ ${#execute[@]} -gt 0 && -f "$host_dir/tactile/samples.jsonl" ]]; then
  bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/export_local_contacts.py" "$host_dir"
fi
echo "本轮数据：$host_dir"
exit "$control_code"
