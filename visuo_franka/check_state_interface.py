"""Read-only ROS checks before retiring or reusing a Panda state interface."""
import sys
import time


def check_controllers(controllers):
    states = {c.name: c.state for c in controllers}
    if states.get('franka_state_controller') != 'running' or any(
            state != 'stopped' for name, state in states.items() if name != 'franka_state_controller'):
        raise RuntimeError('无法确认仅状态控制器运行：'+str(states))


def check_actions(message, now, action):
    age = now-message.header.stamp.to_sec()
    if not -.05 <= age <= .5 or any(s.status not in (2, 3, 4, 5, 8) for s in message.status_list):
        raise RuntimeError('夹爪动作仍活动或状态无法确认：'+action)


def main():
    import rospy
    from actionlib_msgs.msg import GoalStatusArray
    from controller_manager_msgs.srv import ListControllers
    from gripper_probe import RobotMonitor
    from ros_bridge import assert_runtime

    rospy.init_node('visuo_check_state_interface', anonymous=True)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人地址不符')
    service = '/panda_2/controller_manager/list_controllers'
    rospy.wait_for_service(service, timeout=5.)
    listing = rospy.ServiceProxy(service, ListControllers)
    check_controllers(listing().controller)
    if sys.argv[1:] == ['--before-reconnect']:
        # A blocked libfranka session cannot supply a fresh arm pose. Only
        # inspect controller ownership and action servers; never recover or move.
        for action in ('homing', 'move', 'grasp', 'gripper_action', 'stop'):
            topic = '/panda_2/franka_gripper/'+action+'/status'
            msg = rospy.wait_for_message(topic, GoalStatusArray, timeout=2.)
            check_actions(msg, rospy.Time.now().to_sec(), action)
        check_controllers(listing().controller)
        print('旧接口仅状态控制器运行，未发现活动夹爪任务。')
    elif not sys.argv[1:]:
        monitor = RobotMonitor(rospy, 'panda_2')
        initial = monitor.wait()
        deadline = time.monotonic()+2.
        while time.monotonic() < deadline:
            current = monitor.snapshot()
            if all(current[k] > initial[k] for k in ('arm_received_monotonic_s','gripper_received_monotonic_s')):
                check_controllers(listing().controller)
                print('机械臂、夹爪均收到连续新鲜反馈，开口{:.3f}mm。'.format(current['width_m']*1000))
                return
            time.sleep(.02)
        raise RuntimeError('机械臂或夹爪反馈没有持续更新')
    else:
        raise SystemExit('参数无效')


if __name__ == '__main__':
    main()
