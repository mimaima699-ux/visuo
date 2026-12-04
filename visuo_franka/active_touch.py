#!/usr/bin/env python3
"""Bounded Cartesian impedance pressing; fixed gripper width; default preflight."""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from active_touch_policy import PressCycle, closing_axis, sensor_decision
from active_touch_startup import hold_until_ready, wait_connections, TRIP_REASONS
from gripper_probe import RobotMonitor
from return_home import check_realtime_config
from ros_bridge import assert_runtime
from tactile_core import atomic_json, read_tactile
from trajectory import transform

CONTROLLER = 'tactile_press_controller'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tactile', type=Path, required=True)
    p.add_argument('--robot-state', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    import rospy
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Int32
    from controller_manager_msgs.srv import ListControllers, LoadController, SwitchController

    rospy.init_node('visuo_active_tactile_press', anonymous=True, disable_signals=True)
    def interrupt(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人IP与03号不符')
    monitor = RobotMonitor(rospy, 'panda_2')
    monitor.wait()
    robot = monitor.snapshot()
    start = transform(robot['O_T_EE'])
    axis = closing_axis(robot)
    packet = read_tactile(args.tactile)
    decision, _ = sensor_decision(packet, time.monotonic())
    if decision == 'overload':
        raise RuntimeError('当前触觉已超限')
    base = '/panda_2/controller_manager/'
    rospy.wait_for_service(base+'list_controllers', timeout=5)
    listing = rospy.ServiceProxy(base+'list_controllers', ListControllers)
    controllers = listing().controller
    if any(c.state == 'running' and c.name != 'franka_state_controller' for c in controllers):
        raise RuntimeError('其他运动控制器正在运行，拒绝切换')
    args.output.mkdir(parents=True, exist_ok=False)
    plan = dict(schema='active-touch-plan-v1', arm_id='panda_2', execute_requested=args.execute,
                axis_base=axis.tolist(), reference_robot=robot, max_press_m=.003,
                max_speed_m_s=.0005, stiffness_n_m=200, directions=[1, -1],
                contact_sample_seconds=.7, gripper_commanded=False,
                collision_checked=False, geometry_calibrated=False,
                full_object_pose_available=False, tactile_session=packet['session_id'])
    realtime_error = None
    try:
        check_realtime_config(rospy.get_param('/panda_2/franka_control/realtime_config', 'enforce'))
    except RuntimeError as exc:
        realtime_error = str(exc)
    plan['realtime_blocker'] = realtime_error
    atomic_json(args.output/'plan.json', plan)
    atomic_json(args.robot_state, robot)
    print('试压轴（基座系）：{}；正反各最多3mm、0.5mm/s，夹爪开口不变。'.format(axis.tolist()), flush=True)
    if not args.execute:
        print('只读预检完成；实时条件：{}。'.format(realtime_error or '通过'), flush=True)
        return
    if realtime_error:
        raise RuntimeError(realtime_error)
    if decision == 'sample':
        raise RuntimeError('起点已有激活测点，先保存当前接触，不自动从受压状态试探相反方向')
    # Check fresh stationary feedback again immediately before controller loading.
    robot = monitor.snapshot()
    if np.linalg.norm(transform(robot['O_T_EE'])[:3,3]-start[:3,3]) > .0003:
        raise RuntimeError('起点已改变')
    rospy.set_param('/panda_2/'+CONTROLLER, dict(
        type='franka_example_controllers/TactilePressController', arm_id='panda_2',
        joint_names=['panda_2_joint{}'.format(i) for i in range(1,8)]))
    if not any(c.name == CONTROLLER for c in controllers):
        if not rospy.ServiceProxy(base+'load_controller', LoadController)(CONTROLLER).ok:
            raise RuntimeError('专用试压控制器尚未编译/加载，禁止回退到示例控制器')
    trips = {'value': None, 'received': 0.}
    def trip_callback(msg):
        trips.update(value=msg.data, received=time.monotonic())
    subscriber = rospy.Subscriber('/panda_2/'+CONTROLLER+'/trip', Int32, trip_callback, queue_size=1)
    publisher = rospy.Publisher('/panda_2/'+CONTROLLER+'/equilibrium_pose', PoseStamped, queue_size=1, tcp_nodelay=True)
    from tf.transformations import quaternion_from_matrix
    quaternion = quaternion_from_matrix(start)
    def publish(offset):
        m = PoseStamped()
        m.header.stamp = rospy.Time.now()
        m.header.frame_id = 'panda_2_link0'
        pos = start[:3,3]+axis*offset
        m.pose.position.x, m.pose.position.y, m.pose.position.z = pos.tolist()
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = quaternion.tolist()
        publisher.publish(m)
    switch = rospy.ServiceProxy(base+'switch_controller', SwitchController)
    summary = dict(completed=False, samples=0, stopped=False)
    attempted = False
    try:
        wait_connections(lambda: publisher.get_num_connections()>0 and subscriber.get_num_connections()>0,
                         rospy.is_shutdown)
        def startup_guard():
            state = monitor.snapshot(allow_guiding=True)
            arm = monitor.arm.snapshot()
            if arm['robot_mode'] not in (1,2):
                raise RuntimeError('启动期间机器人模式不允许控制')
            pose = transform(state['O_T_EE'])
            relative = start[:3,:3].T@pose[:3,:3]
            if (np.linalg.norm(pose[:3,3]-start[:3,3]) > .0003 or
                    np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)) > .001 or
                    abs(state['width_m']-robot['width_m']) > .0003 or
                    not np.allclose(state['F_T_EE'], robot['F_T_EE'], atol=1e-6)):
                raise RuntimeError('启动期间机器人/夹爪起点改变')
            current = read_tactile(args.tactile)
            if current['session_id'] != packet['session_id']:
                raise RuntimeError('启动期间触觉会话改变')
            response, _ = sensor_decision(current, time.monotonic())
            if response != 'advance':
                raise RuntimeError('启动期间出现触觉接触或超限，停止并保留当前数据')
            atomic_json(args.robot_state, state)
        startup_guard()
        # Verify no controller appeared since preflight.
        if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
            raise RuntimeError('预检后出现其他运动控制器')
        attempted = True
        if not switch(start_controllers=[CONTROLLER], stop_controllers=[], strictness=2, start_asap=True, timeout=3.).ok:
            raise RuntimeError('试压控制器启动失败')
        hold_until_ready(lambda: publish(0.), lambda: (trips['value'], trips['received']),
                         startup_guard, rospy.is_shutdown)
        summary['startup_ready'] = True
        print('控制器握手完成，保护状态正常，开始有界试压。', flush=True)
        cycle = PressCycle(start)
        began = previous = time.monotonic()
        session = packet['session_id']
        captured = set()
        previous_width = robot['width_m']
        last_phase = None
        with (args.output/'events.jsonl').open('x') as log:
            while not rospy.is_shutdown():
                now = time.monotonic()
                if now-began > 45:
                    raise RuntimeError('主动试压总时间到限')
                state = monitor.snapshot(allow_guiding=True)
                arm = monitor.arm.snapshot()
                if arm['robot_mode'] not in (1,2):
                    raise RuntimeError('机械臂模式不允许试压')
                if abs(state['width_m']-previous_width)>.0003:
                    raise RuntimeError('夹爪开口改变')
                if not np.allclose(state['F_T_EE'],robot['F_T_EE'],atol=1e-6):
                    raise RuntimeError('工具坐标改变')
                measured = transform(state['O_T_EE'])
                if np.linalg.norm(measured[:3,3]-start[:3,3]) > .004:
                    raise RuntimeError('实测位移超过4mm')
                relative = start[:3,:3].T@measured[:3,:3]
                if np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))>.035:
                    raise RuntimeError('姿态偏移超过2度')
                if trips['value'] != 0 or now-trips['received']>.1:
                    raise RuntimeError('实时试压保护触发或状态中断：{} {}'.format(
                        trips['value'], TRIP_REASONS.get(trips['value'], '反馈过期或中断')))
                packet = read_tactile(args.tactile)
                if packet['session_id'] != session:
                    raise RuntimeError('触觉会话改变')
                decision, modules = sensor_decision(packet, now)
                offset, take = cycle.step(now-previous, decision, float(np.dot(measured[:3,3]-start[:3,3],axis)))
                phase_key = (cycle.sign, cycle.phase)
                if phase_key != last_phase:
                    phase_names = dict(press='低速试压', sample='保持接触采样',
                                       return_='返回起点', settle='等待稳定', done='完成')
                    label = '返回起点' if cycle.phase == 'return' else phase_names.get(cycle.phase, cycle.phase)
                    print('方向 {:+d}：{}；目标偏移 {:.3f} mm，实测 {:.3f} mm。'.format(
                        cycle.sign, label, offset*1000,
                        float(np.dot(measured[:3,3]-start[:3,3],axis))*1000), flush=True)
                    last_phase = phase_key
                publish(offset)
                atomic_json(args.robot_state,state)
                key=(packet['session_id'],packet['sequence'])
                if take and key not in captured:
                    captured.add(key)
                    log.write(json.dumps(dict(type='stop',reason='contact_modules_'+'_'.join(modules),
                        timestamp_s=time.time(), robot=state, tactile=packet,
                        phase=cycle.phase, offset_m=offset),allow_nan=False)+'\n')
                    log.flush()
                    summary['samples']+=1
                    print('接触采样 {}：模块 {}，触觉序号 {}。'.format(
                        summary['samples'], ','.join(modules), packet['sequence']), flush=True)
                previous=now
                if cycle.phase=='done':
                    summary.update(completed=True,no_contact_directions=cycle.no_contact)
                    break
                time.sleep(.02)
            if rospy.is_shutdown():
                raise RuntimeError('ROS关闭')
    except BaseException as exc:
        summary['error']=str(exc) or type(exc).__name__
        raise
    finally:
        summary['last_trip'] = trips['value']
        summary['command_connections'] = publisher.get_num_connections()
        summary['trip_connections'] = subscriber.get_num_connections()
        if attempted:
            try:
                summary['stopped']=bool(switch(start_controllers=[],stop_controllers=[CONTROLLER],
                    strictness=2,start_asap=True,timeout=2.).ok)
            except Exception as exc:
                summary['stop_error']=str(exc)
            if not summary['stopped']:
                print('无法确认控制器停止，请使用现场停止装置。',flush=True)
        atomic_json(args.output/'summary.json',summary)
        subscriber.unregister()
        rospy.signal_shutdown('active tactile finished')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
