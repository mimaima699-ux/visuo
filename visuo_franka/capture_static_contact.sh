#!/usr/bin/env bash
# Read-only robot observer plus tactile capture. No action goals are sent.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
container_name=calibration-tactile-panda_2
docker_cmd=(docker)
baseline_args=()
if [[ "${1:-}" == --in-contact ]]; then
  baseline_args=(--baseline-from "$task_root/calibration_handoff_20261017/results/tactile_powercycle_response_20261203_01/baseline.json")
elif [[ $# -gt 0 ]]; then
  echo '用法：capture_static_contact.sh [--in-contact]' >&2
  exit 2
fi
if ! docker info >/dev/null 2>&1; then
  echo '请在本机终端验证 sudo，用于只读订阅机器人状态。'
  sudo -v
  docker_cmd=(sudo docker)
fi
if [[ "$("${docker_cmd[@]}" inspect -f '{{.State.Running}}' "$container_name")" != true ]]; then
  echo '机器人状态容器未运行，请先运行 read_robot_now.sh。' >&2
  exit 2
fi
session_name="static_contact_$(date +%Y%m%d_%H%M%S)_$$"
host_dir="$task_root/calibration_handoff_20261017/results/$session_name"
container_dir="/workspace/calibration_handoff/results/$session_name"
mkdir -p "$host_dir"
observer_pid=''
capture_pid=''
cleanup() {
  if [[ -n "$capture_pid" ]]; then kill -TERM "$capture_pid" 2>/dev/null || true; wait "$capture_pid" 2>/dev/null || true; fi
  if [[ -n "$observer_pid" ]]; then kill -TERM "$observer_pid" 2>/dev/null || true; wait "$observer_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
"${docker_cmd[@]}" exec "$container_name" /ros_entrypoint.sh timeout --signal=TERM 130s \
  python3 /workspace/visuo_franka/gripper_probe.py --target real --arm-id panda_2 --observe \
  --tactile "$container_dir/tactile/latest.json" --robot-state "$container_dir/robot_latest.json" \
  --output "$container_dir/unused_observer_events.jsonl" >"$host_dir/robot_observer.log" 2>&1 &
observer_pid=$!
for ((attempt=0; attempt<100; attempt++)); do
  [[ ! -s "$host_dir/robot_latest.json" ]] || break
  if ! kill -0 "$observer_pid" 2>/dev/null; then cat "$host_dir/robot_observer.log"; exit 3; fi
  sleep 0.2
done
if [[ ! -s "$host_dir/robot_latest.json" ]]; then cat "$host_dir/robot_observer.log"; exit 3; fi
if [[ ${#baseline_args[@]} -gt 0 ]]; then
  echo '接触记录模式：沿用本轮重新上电后的空载基线，不重新归零。'
else
  echo '保持两侧空载，采集20帧零点。'
fi
echo '此入口不发送夹紧或机械臂运动指令。'
timeout --signal=TERM --kill-after=3s 100s bash "$task_root/visuo_franka/python.sh" \
  "$task_root/visuo_franka/tactile_capture.py" --port /dev/ttyACM0 --contact-on-n 0.3 \
  "${baseline_args[@]}" \
  --robot-state "$host_dir/robot_latest.json" --output "$host_dir/tactile" \
  >"$host_dir/capture.log" 2>&1 &
capture_pid=$!
for ((attempt=0; attempt<100; attempt++)); do
  [[ ! -s "$host_dir/tactile/baseline.json" ]] || break
  if ! kill -0 "$capture_pid" 2>/dev/null; then cat "$host_dir/capture.log"; exit 4; fi
  sleep 0.2
done
if [[ ! -s "$host_dir/tactile/baseline.json" ]]; then cat "$host_dir/capture.log"; exit 4; fi
echo "空载基线就绪，正在记录。网页 http://127.0.0.1:8765/ 。数据：$host_dir"
echo '本轮约100秒后结束；不自动闭合。结束后按各自传感器坐标导出接触测点。'
set +e
wait "$capture_pid"
capture_code=$?
set -e
capture_pid=''
cat "$host_dir/capture.log"
if [[ "$capture_code" != 0 && "$capture_code" != 124 ]]; then exit "$capture_code"; fi
bash "$task_root/visuo_franka/python.sh" "$task_root/visuo_franka/export_local_contacts.py" "$host_dir"
