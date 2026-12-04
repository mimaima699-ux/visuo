#!/usr/bin/env bash
# Connect robot/gripper state only. No arm controller or gripper goal is sent.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
robot_ip="${1:-172.16.0.3}"
arm_id="${2:-panda_2}"
control_host_ip="${3:-172.16.0.1}"
if [[ ! "${arm_id}" =~ ^panda_[12]$ ]]; then
  echo 'arm_id 必须是 panda_1 或 panda_2' >&2
  exit 2
fi
container_name="calibration-tactile-${arm_id}"
image_name='calibration-handoff:noetic'
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要本机 sudo 验证来访问 Docker；请在终端输入系统密码。'
  docker_cmd=(sudo docker)
  "${docker_cmd[@]}" info >/dev/null
fi
if "${docker_cmd[@]}" image inspect calibration-handoff:control-fix >/dev/null 2>&1; then
  image_name='calibration-handoff:control-fix'
fi
if "${docker_cmd[@]}" image inspect calibration-handoff:active-touch >/dev/null 2>&1; then
  image_name='calibration-handoff:active-touch'
fi
if ! "${docker_cmd[@]}" image inspect "${image_name}" >/dev/null 2>&1; then
  echo "未找到镜像 ${image_name}；尚未启动机器人连接。" >&2
  echo '完整镜像需要较多磁盘空间；请先检查 df -h，或使用已配置 Noetic/libfranka 0.9.2 的控制电脑。' >&2
  echo '如 Docker 中已有其他机器人镜像，请提供 sudo docker image ls 的镜像名。' >&2
  exit 3
fi
if "${docker_cmd[@]}" container inspect "${container_name}" >/dev/null 2>&1; then
  echo "容器 ${container_name} 已存在；本脚本不会修改已有实例。" >&2
  echo "请检查 sudo docker logs ${container_name}。" >&2
  exit 4
fi
mkdir -p "${task_root}/calibration_handoff_20261017/results"
session_name="robot_interface_$(date +%Y%m%d_%H%M%S)_$$"
session_dir="${task_root}/calibration_handoff_20261017/results/${session_name}"
mkdir -p "${session_dir}/ros_logs"
echo "连接 ${arm_id} / ${robot_ip}，本机 ROS_IP=${control_host_ip}。只启动状态与夹爪接口。"
echo "使用镜像：${image_name}"
echo "诊断日志保存在 ${session_dir}/ros_logs；退出后保留容器以便 docker logs 检查。"
"${docker_cmd[@]}" run --detach --name "${container_name}" \
  --label visuo-purpose=tactile-state-only \
  --network host --ipc host --cap-add SYS_NICE \
  --ulimit rtprio=99 --ulimit memlock=-1:-1 \
  -e ROS_IP="${control_host_ip}" -e ROS_MASTER_URI=http://127.0.0.1:11311 \
  -e ROS_LOG_DIR="/workspace/calibration_handoff/results/${session_name}/ros_logs" \
  -v "${task_root}/visuo_franka:/workspace/visuo_franka:ro" \
  -v "${task_root}/calibration_handoff_20261017/launch:/workspace/calibration_handoff/launch:ro" \
  -v "${task_root}/calibration_handoff_20261017/results:/workspace/calibration_handoff/results" \
  "${image_name}" roslaunch /workspace/calibration_handoff/launch/tactile_probe.launch \
    "arm_id:=${arm_id}" "robot_ip:=${robot_ip}"
echo "接口启动请求已提交。用 sudo docker logs -f ${container_name} 查看连接结果。"
if ! "${docker_cmd[@]}" exec "${container_name}" /ros_entrypoint.sh python3 -c '
import sys, time, socket, xmlrpc.client
socket.setdefaulttimeout(1)
master = xmlrpc.client.ServerProxy("http://127.0.0.1:11311")
arm_id = sys.argv[1]
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        code, message, uri = master.lookupService("/visuo_connection_wait", "/" + arm_id + "/controller_manager/list_controllers")
        if code == 1:
            print("ROS master 与控制器服务已就绪。", flush=True)
            sys.exit(0)
    except (OSError, xmlrpc.client.Error):
        pass
    time.sleep(0.5)
sys.exit("30 秒内接口未就绪；请检查 docker logs，暂不执行运动。")
' "${arm_id}"; then
  "${docker_cmd[@]}" logs --tail 80 "${container_name}" >&2 || true
  exit 5
fi
echo '不会执行 homing、move 或 grasp。状态确认后再进行触觉联动预检。'
