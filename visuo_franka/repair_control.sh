#!/usr/bin/env bash
# Compile the corrected driver and install Ubuntu's signed PREEMPT_RT kernel.
# Does not connect to the robot, start a controller, or reboot the computer.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$#" -ne 0 ]]; then
  echo "用法: bash $0" >&2
  exit 2
fi
if [[ ${EUID} -ne 0 ]]; then
  exec sudo bash "$(realpath "$0")"
fi
mkdir -p "${task_root}/calibration_handoff_20261017/results"
exec 9>"${task_root}/calibration_handoff_20261017/results/.tactile_probe.lock"
if ! flock -n 9; then
  echo '已有探测或运动脚本运行，请先停止。' >&2
  exit 3
fi
docker image inspect calibration-handoff:noetic >/dev/null
if [[ "$(docker inspect --format '{{.State.Running}}' calibration-tactile-panda_2 2>/dev/null || true)" == true ]]; then
  echo '机器人接口仍在运行。请先执行 sudo docker stop calibration-tactile-panda_2，再重试。' >&2
  exit 3
fi
# The new image adds one compiled package; all installed ROS dependencies are reused.
echo '1/3：在现有镜像上增量编译修正后的 franka_control。'
docker build --network=host \
  -f "${task_root}/calibration_handoff_20261017/docker/control_fix.Dockerfile" \
  -t calibration-handoff:control-fix "${task_root}/calibration_handoff_20261017"
echo '2/3：验证实际 Noetic 服务请求序列化；不连接机器人。'
docker run --rm --network none calibration-handoff:control-fix python3 -c '
import io
from controller_manager_msgs.srv import SwitchControllerRequest
from franka_msgs.msg import FrankaState
for seconds in (2.0, 3.0, 5.0):
    request = SwitchControllerRequest(start_controllers=[], stop_controllers=[], strictness=2, start_asap=True, timeout=seconds)
    request.serialize(io.BytesIO())
print("Noetic 实际消息序列化检查通过")
'
echo '3/3：安装 Ubuntu 软件源提供的签名实时内核（保留现有 generic 内核）。'
if [[ "$(cat /sys/kernel/realtime 2>/dev/null || true)" != 1 ]]; then
  cache_dir=/mnt/data/mima/franka-kernel-downloads
  mountpoint -q /mnt/data || { echo '/mnt/data 未挂载，停止安装。' >&2; exit 4; }
  available_kb=$(df --output=avail / | tail -n 1)
  if (( available_kb < 1024 * 1024 )); then
    echo '系统盘需至少 1 GiB 可用空间安装内核；请先释放空间。' >&2
    exit 4
  fi
  install -d -m 0755 "$cache_dir" "$cache_dir/partial"
  apt-get update
  apt-get -o "Dir::Cache::archives=${cache_dir}" install -y --no-install-recommends linux-image-realtime
fi
if docker container inspect calibration-tactile-panda_2 >/dev/null 2>&1; then
  archived_name="calibration-tactile-panda_2-before-fix-$(date +%Y%m%d_%H%M%S)"
  docker rename calibration-tactile-panda_2 "$archived_name"
  echo "原停止容器及日志已保留：${archived_name}"
fi
echo '程序补丁构建与环境安装完成；没有连接或移动机器人，也没有重启电脑。'
echo '请重启时在 GRUB 的 Advanced options for Ubuntu 中选择带 realtime 的内核。'
echo '进入系统后运行：uname -r; cat /sys/kernel/realtime，应分别包含 realtime 并输出 1。'
echo '不要先运行回位；确认有线网络和 FCI 后，先运行 connect_robot.sh 与不带 --execute 的 return_home.sh。'
