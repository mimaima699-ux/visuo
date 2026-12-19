#!/usr/bin/env bash
# One command to close, press and record; default remains read-only.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
execute=()
continuous=()
pressure=()
bilateral=()
contact=()
for arg in "$@"; do
  case "$arg" in
    --execute) execute=(--execute) ;;
    --continuous-close) continuous=(--continuous-close) ;;
    --press-to-force) pressure=(--press-to-force) ;;
    --bilateral-pressure) bilateral=(--bilateral-pressure) ;;
    --bilateral-contact) contact=(--bilateral-contact) ;;
    -h|--help) echo '用法：close_until_patch.sh [--bilateral-contact | --press-to-force [--bilateral-pressure]] [--continuous-close] [--execute]；默认只预检。'; exit 0 ;;
    *) echo '用法：close_until_patch.sh [--bilateral-contact | --press-to-force [--bilateral-pressure]] [--continuous-close] [--execute]；默认只预检。' >&2; exit 2 ;;
  esac
done
if [[ ${#bilateral[@]} -gt 0 && ${#pressure[@]} -eq 0 ]]; then
  echo '--bilateral-pressure需要--press-to-force。' >&2; exit 2
fi
if [[ ${#contact[@]} -gt 0 && ${#pressure[@]} -gt 0 ]]; then
  echo '--bilateral-contact与--press-to-force不能同时使用。' >&2; exit 2
fi
results="$task_root/calibration_handoff_20261017/results"
mkdir -p "$results"
if [[ $(( ${#pressure[@]} + ${#contact[@]} )) -gt 0 && -z "${VISUO_TACTILE_BASELINE:-}" ]]; then
  echo '加压模式需用VISUO_TACTILE_BASELINE指定当前上电/安装的有效空载基线，不沿用历史默认。' >&2; exit 4
fi
baseline="${VISUO_TACTILE_BASELINE:-$results/tactile_powercycle_response_20261203_01/baseline.json}"
module_map=()
if [[ -n "${VISUO_TACTILE_MODULE_MAP:-}" ]]; then
  [[ -r "$VISUO_TACTILE_MODULE_MAP" ]] || { echo '接口映射文件不可读。' >&2; exit 4; }
  module_map=(--module-map "$VISUO_TACTILE_MODULE_MAP")
fi
[[ -r "$baseline" ]] || { echo "缺少指定空载基线：$baseline" >&2; exit 4; }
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
echo "本轮使用基线：$baseline"
timeout --signal=TERM --kill-after=3s 200s bash "$task_root/visuo_franka/python.sh" \
  "$task_root/visuo_franka/tactile_capture.py" --port /dev/ttyACM0 --contact-on-n .3 \
  --patch-safety "${pressure[@]}" "${bilateral[@]}" "${contact[@]}" "${module_map[@]}" --baseline-from "$baseline" --robot-state "$host/robot_latest.json" \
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
if [[ ${#contact[@]} -gt 0 ]]; then
  echo '本轮同帧双侧有效点停加深、连续3帧确认；单侧响应继续慢夹，独立力限仍会保护停止。'
elif [[ ${#bilateral[@]} -gt 0 ]]; then
  echo '本轮按双侧较弱侧峰值1.1达标；单侧响应继续慢夹，任一侧测点1.2停加深、1.5硬中止；有效点至少0.3，均为未独立标定的解码单位。'
elif [[ ${#pressure[@]} -gt 0 ]]; then
  echo '本轮按力目标停加深：任一测点法向变化达到1.0即停；有效点至少0.3且超过噪声门限，现解码单位未独立校准为N。'
fi
set +e
"${docker_cmd[@]}" exec -i "$container" /ros_entrypoint.sh \
  timeout --signal=TERM --kill-after=5s 175s python3 -u /workspace/visuo_franka/close_until_patch.py \
  --tactile "$remote/tactile/latest.json" --robot-state "$remote/robot_latest.json" \
  --output "$remote/control" "${execute[@]}" "${continuous[@]}" "${pressure[@]}" "${bilateral[@]}" "${contact[@]}"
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
