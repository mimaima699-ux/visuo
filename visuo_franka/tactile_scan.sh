#!/usr/bin/env bash
# One capture process and one action sequence; never rezero a loaded pad.
set -euo pipefail
execute=()
path_clear=()
single_site=()
continuous=()
adaptive=()
pressure=()
bilateral=()
contact=()
relative=()
for arg in "$@"; do
  case "$arg" in
    --execute) execute=(--execute) ;;
    --path-clear) path_clear=(--path-clear) ;;
    --single-site) single_site=(--single-site) ;;
    --continuous-close) continuous=(--continuous-close) ;;
    --adaptive-small-steps) adaptive=(--adaptive-small-steps) ;;
    --press-to-force) pressure=(--press-to-force) ;;
    --bilateral-pressure) bilateral=(--bilateral-pressure) ;;
    --bilateral-contact) contact=(--bilateral-contact) ;;
    --relative-unload) relative=(--relative-unload) ;;
    *) echo '用法：tactile_scan.sh [--adaptive-small-steps] [--execute --path-clear] 或 [--single-site --execute]，可加--continuous-close、--bilateral-contact或--press-to-force [--bilateral-pressure]、--relative-unload；默认只读预检。' >&2; exit 2 ;;
  esac
done
if [[ ${#bilateral[@]} -gt 0 && ${#pressure[@]} -eq 0 ]]; then
  echo '--bilateral-pressure需要--press-to-force。' >&2; exit 2
fi
if [[ ${#contact[@]} -gt 0 && ${#pressure[@]} -gt 0 ]]; then
  echo '--bilateral-contact与--press-to-force不能同时使用。' >&2; exit 2
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
results="$task_root/calibration_handoff_20261017/results"
baseline="${VISUO_TACTILE_BASELINE:-}"
module_map=()
if [[ -n "${VISUO_TACTILE_MODULE_MAP:-}" ]]; then
  [[ -r "$VISUO_TACTILE_MODULE_MAP" ]] || { echo '接口映射文件不可读。' >&2; exit 4; }
  module_map=(--module-map "$VISUO_TACTILE_MODULE_MAP")
fi
[[ -r "$baseline" ]] || { echo '请用VISUO_TACTILE_BASELINE指定本次有效空载基线；不自动沿用历史零点。' >&2; exit 4; }
if [[ ${#relative[@]} -gt 0 && ${#execute[@]} -gt 0 && ${#path_clear[@]} -eq 0 ]]; then
  echo '相对卸载需要--path-clear确认物体固定及张开/换位空间；不凭力下降单独放行。' >&2; exit 4
fi
if [[ ${#adaptive[@]} -gt 0 ]]; then
  [[ ${#single_site[@]} -eq 0 ]] || { echo '自主小步与单位置模式不能同时使用。' >&2; exit 4; }
  geometry="${VISUO_TACTILE_GEOMETRY:-}"
  mesh="${VISUO_TACTILE_CAD:-$task_root/pose6d_share/models/cad/zhu_pian.obj}"
  [[ -r "$geometry" && -r "$mesh" ]] || { echo '自主小步需要VISUO_TACTILE_GEOMETRY指定已验证的安装/编号/内向法向，以及真实物体CAD；不使用视觉。' >&2; exit 4; }
  # Fail before Docker, serial capture or action clients on draft geometry.
  bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/adaptive_small_step_worker.py" \
    --control "$results/not_created/control" --geometry "$geometry" --mesh "$mesh" --check-only
  echo '自主小步的--path-clear指：固定起点周围触面内半径3mm，含张开、定制夹爪及线缆的整段净空间。'
fi
if [[ ${#execute[@]} -gt 0 && ${#path_clear[@]} -eq 0 && ${#single_site[@]} -eq 0 ]]; then
  echo '先省略--execute预检并查看方向；现场确认物体固定及换点空间后使用--execute --path-clear。' >&2
  exit 4
fi
[[ "$(cat /sys/kernel/realtime 2>/dev/null || true)" == 1 ]] || { echo '需要实时内核。' >&2; exit 4; }
exec 9>"$results/.tactile_probe.lock"
flock -n 9 || { echo '已有触觉/运动任务运行。' >&2; exit 3; }
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机终端sudo验证，用于ROS接口。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container=calibration-tactile-panda_2
if [[ ${#execute[@]} -gt 0 ]]; then
  for marker in .tactile_press_startup_fix_v2 .gripper_feedback_fresh_v1; do
    "${docker_cmd[@]}" exec "$container" test -f "/workspace/calibration_handoff/$marker" || {
      echo '当前接口缺少启动或新鲜反馈补丁；先build_active_touch.sh，停止旧接口再prepare_active_touch.sh。' >&2
      exit 4
    }
  done
fi
name="tactile_scan_$(date +%Y%m%d_%H%M%S)_$$"
host="$results/$name"
remote="/workspace/calibration_handoff/results/$name"
mkdir "$host"
capture_pid=''
worker_pid=''
cleanup() {
  if [[ -n "$capture_pid" ]]; then
    kill -TERM "$capture_pid" 2>/dev/null || true
    wait "$capture_pid" 2>/dev/null || true
  fi
  if [[ -n "$worker_pid" ]]; then
    kill -TERM "$worker_pid" 2>/dev/null || true
    wait "$worker_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if [[ ${#adaptive[@]} -gt 0 ]]; then
  timeout --signal=TERM --kill-after=3s 660s bash "$task_root/visuo_franka/python.sh" \
    "$task_root/visuo_franka/adaptive_small_step_worker.py" --control "$host/control" \
    --geometry "$geometry" --mesh "$mesh" >"$host/planner.log" 2>&1 &
  worker_pid=$!
  for ((n=0; n<100; n++)); do
    if ! kill -0 "$worker_pid" 2>/dev/null; then cat "$host/planner.log"; exit 5; fi
    [[ -r "$host/adaptive/ready.json" ]] && break
    sleep .1
  done
  [[ -r "$host/adaptive/ready.json" ]] || { cat "$host/planner.log"; exit 5; }
fi
echo "沿用空载基线（不归零）：$baseline"
timeout --signal=TERM --kill-after=3s 660s bash "$task_root/visuo_franka/python.sh" \
  "$task_root/visuo_franka/tactile_capture.py" --port /dev/ttyACM0 --contact-on-n .3 \
  --patch-safety "${pressure[@]}" "${bilateral[@]}" "${contact[@]}" "${module_map[@]}" --baseline-from "$baseline" --robot-state "$host/robot_latest.json" \
  --output "$host/tactile" >"$host/capture.log" 2>&1 &
capture_pid=$!
ready=false
for ((n=0; n<100; n++)); do
  if ! kill -0 "$capture_pid" 2>/dev/null; then cat "$host/capture.log"; exit 5; fi
  if bash "$task_root/visuo_franka/python.sh" - "$host/tactile/latest.json" <<'PY'
import sys,time
from tactile_core import read_tactile
from close_patch_policy import checked_packet
try:
    p=read_tactile(sys.argv[1])
except (OSError,KeyError,ValueError,RuntimeError,TypeError):
    raise SystemExit(1)
try:
    checked_packet(p,time.monotonic(),p['session_id'])
except (KeyError,ValueError,RuntimeError,TypeError) as exc:
    print(str(exc),file=sys.stderr)
    raise SystemExit(6)
PY
  then
    ready=true
    break
  else
    check_code=$?
    if [[ "$check_code" -eq 6 ]]; then
      echo "采集通信已就绪，但触觉安全检查未通过；未发送运动。数据：$host" >&2
      exit 6
    fi
  fi
  sleep .1
done
[[ "$ready" == true ]] || { cat "$host/capture.log"; exit 5; }
set +e
"${docker_cmd[@]}" exec -i "$container" /ros_entrypoint.sh \
  python3 -u /workspace/visuo_franka/tactile_scan.py \
  --tactile "$remote/tactile/latest.json" --robot-state "$remote/robot_latest.json" \
  --output "$remote/control" "${execute[@]}" "${path_clear[@]}" "${single_site[@]}" "${continuous[@]}" "${adaptive[@]}" "${pressure[@]}" "${bilateral[@]}" "${contact[@]}" "${relative[@]}"
code=$?
set -e
cleanup
capture_pid=''
worker_pid=''
if [[ "$code" -ne 0 ]]; then
  "${docker_cmd[@]}" logs --tail 120 "$container" >"$host/driver_tail.log" 2>&1 || true
fi
echo "本轮多位置数据：$host"
exit "$code"
