#!/usr/bin/env bash
# One bounded gripper step; all ROS actions use the existing Noetic driver.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
execute=()
mode='once'
for argument in "$@"; do
  case "$argument" in
    --execute) execute=(--execute) ;;
    --until-contact) mode='until_contact' ;;
    *) echo "用法: bash $0 [--until-contact] [--execute]；默认只预检。" >&2; exit 2 ;;
  esac
done
results="${task_root}/calibration_handoff_20261017/results"
mkdir -p "${results}"
exec 9>"${results}/.tactile_probe.lock"
if ! flock -n 9; then
  echo '已有触觉探测脚本运行，本次不启动。' >&2
  exit 3
fi
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机终端 sudo 验证以运行现有容器里的 ROS 程序。'
  sudo -v
  docker_cmd=(sudo -n docker)
fi
container_name='calibration-tactile-panda_2'
if [[ "$("${docker_cmd[@]}" inspect --format '{{.State.Running}}' "${container_name}")" != true ]]; then
  echo "${container_name} 未运行；先连接机器人接口。" >&2
  exit 3
fi
"${docker_cmd[@]}" exec "${container_name}" test -r /workspace/visuo_franka/gripper_probe.py
run_name="probe_${mode}_$(date +%Y%m%d_%H%M%S)_$$"
run_dir="${results}/${run_name}"
mkdir -p "${run_dir}"
capture_pid=''
cleanup() {
  if [[ -n "${capture_pid}" ]]; then
    kill -TERM "${capture_pid}" 2>/dev/null || true
    wait "${capture_pid}" || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo '保持两侧触面空载。采集零点；有接触时不要将受压状态设为零点。'
"${task_root}/visuo_franka/python.sh" "${task_root}/visuo_franka/tactile_capture.py" \
  --port /dev/ttyACM0 --contact-on-n 0.3 \
  --output "${run_dir}/tactile" --robot-state "${run_dir}/robot_latest.json" \
  >"${run_dir}/capture.log" 2>&1 &
capture_pid=$!
ready=false
for ((attempt=0; attempt<100; attempt++)); do
  if ! kill -0 "${capture_pid}" 2>/dev/null; then
    cat "${run_dir}/capture.log" >&2
    exit 4
  fi
  if "${task_root}/visuo_franka/python.sh" - "${run_dir}/tactile/latest.json" <<'PY'
import sys
from tactile_core import read_tactile
try:
    read_tactile(sys.argv[1])
except (OSError, ValueError, RuntimeError, KeyError, TypeError):
    raise SystemExit(1)
PY
  then
    ready=true
    break
  fi
  sleep 0.2
done
if [[ "${ready}" != true ]]; then
  cat "${run_dir}/capture.log" >&2
  echo '采集未在限定时间内就绪；未发送夹爪命令。' >&2
  exit 5
fi
container_run="/workspace/calibration_handoff/results/${run_name}"
motion_args=(--single-step --step-m 0.0005 --max-closure-m 0.0005)
if [[ "$mode" == until_contact ]]; then
  motion_args=(--until-contact --step-m 0.001 --max-closure-m 0.02 --step-timeout-s 4 --duration-s 90)
fi
probe_args=(python3 /workspace/visuo_franka/gripper_probe.py
  --target real --arm-id panda_2 "${motion_args[@]}" --speed-m-s 0.001
  --tactile "${container_run}/tactile/latest.json"
  --robot-state "${container_run}/robot_latest.json"
  --output "${container_run}/events.jsonl")
echo '执行 ROS 只读预检。'
"${docker_cmd[@]}" exec "${container_name}" /ros_entrypoint.sh "${probe_args[@]}"
if [[ "${#execute[@]}" -ne 0 ]]; then
  if [[ "$mode" == until_contact ]]; then
    echo '预检通过：每步总开口减小 1mm，速度 1mm/s，累计最多 20mm、90秒；任意一侧接触即停止。'
  else
    echo '预检通过：现在试探一步，最多闭合 0.5mm；接触即停，无接触也不自动继续。'
  fi
  probe_status=0
  "${docker_cmd[@]}" exec "${container_name}" /ros_entrypoint.sh \
    timeout --signal=TERM --kill-after=5s 120s "${probe_args[@]}" --execute || probe_status=$?
  if [[ "$probe_status" -ne 0 ]]; then
    echo "本轮未完成（退出码 ${probe_status}）。数据保存于 ${run_dir}" >&2
    exit "$probe_status"
  fi
fi
if [[ "${#execute[@]}" -ne 0 && "$mode" == until_contact ]]; then
  candidate="${results}/paxini_vendor_review_20261201/PX6AX-GEN4-GR-M2824-Gripper_candidate.json"
  if [[ -r "$candidate" && -r "${run_dir}/events.jsonl" ]]; then
    "${task_root}/visuo_franka/python.sh" "${task_root}/visuo_franka/tactile_local.py" \
      --candidate "$candidate" --events "${run_dir}/events.jsonl" \
      --output "${run_dir}/contact_local_assumed.json" || \
      echo '接触位置离线映射未完成；原始探测数据已保留。' >&2
  fi
fi
echo "本轮完成。数据保存于 ${run_dir}"
