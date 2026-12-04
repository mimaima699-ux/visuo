#!/usr/bin/env bash
# One command to close, press and record; default remains read-only.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --execute ) ]]; then
  echo '用法：close_until_patch.sh [--execute]；默认只预检。' >&2; exit 2
fi
execute=()
[[ $# -eq 0 ]] || execute=(--execute)
results="$task_root/calibration_handoff_20261017/results"
mkdir -p "$results"
exec 9>"$results/.tactile_probe.lock"
flock -n 9 || { echo '已有触觉/运动程序运行。' >&2; exit 3; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '在本机终端验证sudo，一次完成自动闭合、加压和采点。'
  sudo -v; docker_cmd=(sudo -n docker)
fi
container=calibration-tactile-panda_2
[[ "$("${docker_cmd[@]}" inspect "$container" --format '{{.State.Running}}')" == true ]] || {
  echo '机器人接口未运行。' >&2; exit 4;
}
baseline="$results/tactile_powercycle_response_20261203_01/baseline.json"
[[ -r "$baseline" ]] || { echo '缺少已确认空载基线。' >&2; exit 4; }
name="close_patch_$(date +%Y%m%d_%H%M%S)_$$"
host="$results/$name"
remote="/workspace/calibration_handoff/results/$name"
mkdir "$host"
capture_pid=''
cleanup() {
  if [[ -n "$capture_pid" ]]; then
    kill -TERM "$capture_pid" 2>/dev/null || true
    wait "$capture_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo '沿用空载基线，不把接触归零；传感器重新上电或安装改变后须更新基线。'
timeout --signal=TERM --kill-after=3s 200s bash "$task_root/visuo_franka/python.sh" \
  "$task_root/visuo_franka/tactile_capture.py" --port /dev/ttyACM0 --contact-on-n .3 \
  --patch-safety --baseline-from "$baseline" --robot-state "$host/robot_latest.json" \
  --output "$host/tactile" >"$host/capture.log" 2>&1 &
capture_pid=$!
ready=false
for ((attempt=0; attempt<100; attempt++)); do
  if ! kill -0 "$capture_pid" 2>/dev/null; then cat "$host/capture.log"; exit 5; fi
  if bash "$task_root/visuo_franka/python.sh" - "$host/tactile/latest.json" <<'PY'
import sys, time
from tactile_core import read_tactile
from close_patch_policy import checked_packet
try:
    p=read_tactile(sys.argv[1]);checked_packet(p,time.monotonic(),p['session_id'])
except (OSError,KeyError,ValueError,RuntimeError,TypeError):
    raise SystemExit(1)
PY
  then ready=true; break; fi
  sleep .1
done
[[ "$ready" == true ]] || { cat "$host/capture.log"; echo '采集未就绪，未闭合。'; exit 5; }
echo '自动流程：闭合找接触→缓慢加压并累计响应→每侧至少1点重复验证；接触后额外最多3mm，机械臂不换位。'
set +e
"${docker_cmd[@]}" exec -i "$container" /ros_entrypoint.sh \
  timeout --signal=TERM --kill-after=5s 175s python3 -u /workspace/visuo_franka/close_until_patch.py \
  --tactile "$remote/tactile/latest.json" --robot-state "$remote/robot_latest.json" \
  --output "$remote/control" "${execute[@]}"
code=$?
set -e
if [[ "$code" -ne 0 ]]; then
  "${docker_cmd[@]}" logs --tail 100 "$container" >"$host/driver_tail.log" 2>&1 || true
fi
cleanup; capture_pid=''
if [[ ${#execute[@]} -gt 0 && -f "$host/tactile/samples.jsonl" ]]; then
  bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/export_local_contacts.py" "$host"
fi
echo "本轮数据：$host"
exit "$code"
