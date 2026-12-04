#!/usr/bin/env bash
# Start/reuse the project's state interface and subscribe once; no motion goals.
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
container_name=calibration-tactile-panda_2
docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  echo '需要在本机终端验证 sudo，以读取 Docker 中的 ROS 状态。'
  sudo -v
  docker_cmd=(sudo docker)
fi
if "${docker_cmd[@]}" container inspect "$container_name" >/dev/null 2>&1; then
  running="$("${docker_cmd[@]}" inspect -f '{{.State.Running}}' "$container_name")"
  if [[ "$running" != true ]]; then
    purpose="$("${docker_cmd[@]}" inspect -f '{{index .Config.Labels "visuo-purpose"}}' "$container_name")"
    if [[ "$purpose" != tactile-state-only ]]; then
      echo '已有停止容器未标记为本项目状态接口，请先检查其配置；未启动。' >&2
      exit 2
    fi
    "${docker_cmd[@]}" start "$container_name"
  fi
else
  bash "$task_root/visuo_franka/connect_robot.sh"
fi
diagnose_read_failure() {
  local read_status=$?
  trap - ERR
  local diagnostic_dir="$task_root/calibration_handoff_20261017/results/robot_read_failure_$(date +%Y%m%d_%H%M%S)_$$"
  mkdir -p "$diagnostic_dir"
  "${docker_cmd[@]}" logs --tail 200 "$container_name" >"$diagnostic_dir/container_tail.log" 2>&1 || true
  python3 - "$diagnostic_dir" <<'DIAG'
import json, socket, sys
from pathlib import Path
folder = Path(sys.argv[1])
checks = {}
for name, host, port in [('ROS master', '127.0.0.1', 11311),
                         ('机器人网页', '172.16.0.3', 443),
                         ('FCI', '172.16.0.3', 1337)]:
    try:
        with socket.create_connection((host, port), timeout=2):
            checks[name] = 'TCP可达'
    except OSError as exc:
        checks[name] = str(exc)
    print('{}：{}'.format(name, checks[name]))
lines = (folder/'container_tail.log').read_text(errors='replace').splitlines()
errors = [line for line in lines if any(key in line for key in
          ('UDP receive', 'state read failed', 'Exception reading gripper', 'process has died'))]
for line in errors[-3:]:
    print(line)
(folder/'network.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2)+'\n')
print('诊断已保存：'+str(folder))
print('若网页可达但FCI不可达，请在Desk现场确认机器人状态并恢复FCI。')
print('连接恢复后须重新启动状态接口以建立新会话；本脚本不会自动重启、恢复错误或发送运动。')
DIAG
  exit "$read_status"
}
trap diagnose_read_failure ERR
"${docker_cmd[@]}" exec -i "$container_name" /ros_entrypoint.sh python3 - <<'PY'
import json, math, time
from pathlib import Path
import rospy
from franka_msgs.msg import FrankaState
from sensor_msgs.msg import JointState

rospy.init_node('visuo_read_robot_now', anonymous=True, disable_signals=True)
if rospy.get_param('/use_sim_time', False):
    raise SystemExit('当前是仿真时间，拒绝当作实机状态。')
topics = [('/panda_2/franka_state_controller/franka_states', FrankaState),
          ('/panda_2/franka_gripper/joint_states', JointState)]
messages = []
def receive(topic, message_type, timeout):
    try:
        return rospy.wait_for_message(topic, message_type, timeout=timeout)
    except rospy.ROSException:
        raise SystemExit('读取失败：{}秒内没有收到 {}；接下来检查接口日志与网络。'.format(timeout, topic))

for topic, message_type in topics:
    # Require advancing stamps and recent feedback, rather than a saved JSON.
    previous = receive(topic, message_type, 30)
    deadline = time.monotonic()+8
    while True:
        msg = receive(topic, message_type, 3)
        age = (rospy.Time.now()-msg.header.stamp).to_sec()
        if msg.header.stamp > previous.header.stamp and 0 <= age < 1:
            messages.append(msg)
            break
        if time.monotonic() > deadline:
            raise SystemExit('反馈未更新或过期：'+topic)
arm, gripper = messages
stamp_gap = abs((arm.header.stamp-gripper.header.stamp).to_sec())
if stamp_gap > 1 or (rospy.Time.now()-arm.header.stamp).to_sec() > 1:
    raise SystemExit('机械臂与夹爪状态时间差过大，请重试。')
names = ['panda_2_finger_joint1','panda_2_finger_joint2']
positions = dict(zip(gripper.name, gripper.position))
width = sum(positions[n] for n in names)
if not math.isfinite(width) or not 0 <= width <= .085:
    raise SystemExit('夹爪开口反馈无效。')
matrix = lambda values: [[float(values[4*c+r]) for c in range(4)] for r in range(4)]
state = {'timestamp_s':time.time(), 'target':'real', 'arm_id':'panda_2',
         'robot_mode':int(arm.robot_mode), 'q_rad':list(arm.q),
         'dq_rad_s':list(arm.dq), 'O_T_EE':matrix(arm.O_T_EE),
         'F_T_EE':matrix(arm.F_T_EE), 'width_m':width,
         'arm_ros_stamp_s':arm.header.stamp.to_sec(),
         'gripper_ros_stamp_s':gripper.header.stamp.to_sec(),
         'current_errors':[k for k in arm.current_errors.__slots__ if getattr(arm.current_errors,k)],
         'source':'live_ros_subscription_readonly'}
folder = Path('/workspace/calibration_handoff/results')
path = folder/('robot_mount_snapshot_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
print('当前夹爪反馈总开口：{:.3f} mm'.format(width*1000))
print('末端位置（基座系）：'+str([round(state['O_T_EE'][r][3]*1000,3) for r in range(3)])+' mm')
print('关节位置：'+str(state['q_rad']))
print('机器人模式：{}；错误：{}'.format(state['robot_mode'],state['current_errors']))
print('快照已保存：'+str(path))
print('如用于安装标定，请保持开口不变，记录同一开口下两块黑色触面的实际净间距；不要套用历史30mm。')
PY
