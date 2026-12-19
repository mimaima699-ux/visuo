"""Move between two unloaded scan sites using the existing bounded controller."""
import time
import numpy as np

from active_touch_startup import wait_connections, hold_until_ready, TRIP_REASONS
from gripper_probe import ArmMotionGuard
from tactile_core import atomic_json
from trajectory import transform, rotation_distance

CONTROLLER = 'tactile_press_controller'


def transfer(rospy, monitor, target, origin, robot_file, read_packet, unload_guard, record,
             small_step_bounds=None):
    from controller_manager_msgs.srv import ListControllers, LoadController, SwitchController
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Int32
    from tf.transformations import quaternion_from_matrix

    state = monitor.wait()
    start = transform(state['O_T_EE'])
    anchor = transform(origin['O_T_EE'])
    destination = np.asarray(target['position_base_m'], dtype=float)
    if destination.shape != (3,) or not np.isfinite(destination).all():
        raise ValueError('换点目标无效')
    if small_step_bounds is None:
        if np.linalg.norm(destination-start[:3, 3]) > .0025:
            raise RuntimeError('换点段超过2.5mm；必须从当前状态重新检查')
        if np.linalg.norm(destination-anchor[:3, 3]) > .00101:
            raise RuntimeError('换点目标偏离实验原点超过1mm')
    else:
        from tactile_small_step import SmallStepBounds
        if not isinstance(small_step_bounds, SmallStepBounds):
            raise ValueError('自主小步边界配置无效')
        desired = start.copy()
        desired[:3, 3] = destination
        small_step_bounds.check(start, desired, anchor)
    if rotation_distance(anchor, start) > .001:
        raise RuntimeError('换点起始姿态偏离原始姿态')
    width = state['width_m']
    base = '/panda_2/controller_manager/'
    listing = rospy.ServiceProxy(base+'list_controllers', ListControllers)
    if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
        raise RuntimeError('其他运动控制器正在运行')
    rospy.set_param('/panda_2/'+CONTROLLER, dict(type='franka_example_controllers/TactilePressController',
        arm_id='panda_2', joint_names=['panda_2_joint{}'.format(i) for i in range(1, 8)]))
    if not any(c.name == CONTROLLER for c in listing().controller):
        if not rospy.ServiceProxy(base+'load_controller', LoadController)(CONTROLLER).ok:
            raise RuntimeError('有界控制器加载失败')
    status = dict(value=None, received=0.)
    def callback(msg):
        status.update(value=msg.data, received=time.monotonic())
    subscriber = rospy.Subscriber('/panda_2/'+CONTROLLER+'/trip', Int32, callback, queue_size=1)
    publisher = rospy.Publisher('/panda_2/'+CONTROLLER+'/equilibrium_pose', PoseStamped,
                                queue_size=1, tcp_nodelay=True)
    quaternion = quaternion_from_matrix(start)
    def publish(position):
        msg = PoseStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'panda_2_link0'
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = position.tolist()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = quaternion.tolist()
        publisher.publish(msg)
    switch = rospy.ServiceProxy(base+'switch_controller', SwitchController)
    attempted, stopped = False, False
    result = dict(completed=False, site=target, arm_commanded=False)
    def guard():
        current = monitor.snapshot(allow_guiding=True)
        arm = monitor.arm.snapshot()
        if arm['robot_mode'] not in (1, 2):
            raise RuntimeError('机器人模式不允许换点')
        pose = transform(current['O_T_EE'])
        if small_step_bounds is None:
            if (np.linalg.norm(pose[:3, 3]-start[:3, 3]) > .003 or
                    np.linalg.norm(pose[:3, 3]-anchor[:3, 3]) > .002):
                raise RuntimeError('换点实测位置越界')
        else:
            small_step_bounds.guard_measured(pose, start, anchor)
        if rotation_distance(start, pose) > .01:
            raise RuntimeError('换点姿态改变')
        if (abs(current['width_m']-width) > .0003 or
                not np.allclose(current['F_T_EE'], origin['F_T_EE'], atol=1e-6)):
            raise RuntimeError('换点时开口或工具坐标改变')
        packet = read_packet()
        unload_guard(packet)
        atomic_json(robot_file, current)
        return current
    try:
        wait_connections(lambda: publisher.get_num_connections()>0 and subscriber.get_num_connections()>0,
                         rospy.is_shutdown, clock=time.monotonic, pause=time.sleep)
        guard()
        if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
            raise RuntimeError('启动前出现其他运动控制器')
        attempted = True
        if not switch(start_controllers=[CONTROLLER], stop_controllers=[], strictness=2,
                      start_asap=True, timeout=3.).ok:
            raise RuntimeError('换点控制器启动失败')
        result['arm_commanded'] = True
        def startup_guard():
            current = guard()
            if np.linalg.norm(transform(current['O_T_EE'])[:3, 3]-start[:3, 3]) > .0003:
                raise RuntimeError('控制器启动期间位置改变')
        hold_until_ready(lambda: publish(start[:3, 3]),
                         lambda: (status['value'], status['received']), startup_guard, rospy.is_shutdown,
                         clock=time.monotonic, pause=time.sleep)
        began = previous = time.monotonic()
        goal = start[:3, 3].copy()
        stable_at = None
        last_sequence = -1
        while not rospy.is_shutdown():
            now = time.monotonic()
            if now-previous > .1 or now-began > 20:
                raise RuntimeError('换点周期或总时间超限')
            current = guard()
            if status['value'] != 0 or not 0 <= time.monotonic()-status['received'] <= .1:
                raise RuntimeError('实时保护：{} {}'.format(status['value'], TRIP_REASONS.get(status['value'], '反馈过期')))
            delta = destination-goal
            step = .0005*(now-previous)
            goal = destination.copy() if np.linalg.norm(delta) <= step else goal+step*delta/np.linalg.norm(delta)
            publish(goal)
            pose = transform(current['O_T_EE'])
            settled = (np.linalg.norm(pose[:3, 3]-destination) <= .00015 and
                       np.max(np.abs(current['dq_rad_s'])) < .01 and
                       np.linalg.norm(goal-destination) < 1e-9)
            stable_at = (now if stable_at is None else stable_at) if settled else None
            packet = read_packet()
            if packet['sequence'] != last_sequence:
                last_sequence = packet['sequence']
                record('transfer_sample', site=target, robot=current, tactile=packet)
            if stable_at is not None and now-stable_at >= .5:
                result.update(completed=True, final_robot=current)
                break
            previous = now
            time.sleep(.02)
        if not result['completed']:
            raise RuntimeError('ROS关闭，换点中断')
    except BaseException as exc:
        result['error'] = str(exc) or type(exc).__name__
        raise
    finally:
        try:
            if attempted:
                stopped = bool(switch(start_controllers=[], stop_controllers=[CONTROLLER], strictness=2,
                                      start_asap=True, timeout=2.).ok)
                if not stopped:
                    result['completed'] = False
                    raise RuntimeError('换点控制器停止未确认，请使用现场停止装置')
        finally:
            result['controller_stop_confirmed'] = stopped
            record('transfer_result', result=result)
            subscriber.unregister()
            publisher.unregister()
    # Build a new stationary window at the new site, not the earlier origin.
    monitor.motion_guard = ArmMotionGuard()
    monitor.wait()
    return result
