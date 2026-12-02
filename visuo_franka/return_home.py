#!/usr/bin/env python3
"""Return panda_2 to the user's joint target using the existing ROS bridge."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from trajectory import build_plan, joints

TARGET = [0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398]


def check_realtime_config(config, realtime_file=Path('/sys/kernel/realtime')):
    if config != 'enforce':
        return
    try:
        supported = realtime_file.read_text().strip() == '1'
    except OSError:
        supported = False
    if not supported:
        raise RuntimeError('realtime_config=enforce，但宿主机未报告 PREEMPT_RT 实时内核；'
                           '本次不启动运动控制器。请使用已配置实时内核的控制电脑或启动实时内核。')


def make_plan(state):
    delta = float(np.max(np.abs(joints(state['q_rad']) - joints(TARGET))))
    duration = max(30.0, 1.05 * 1.875 * delta / 0.06)
    return build_plan([state['q_rad'], TARGET], arm_id='panda_2',
                      segment_seconds=duration,
                      metadata={'F_T_EE': state['F_T_EE'],
                                'source': {'type': 'robot_snapshot', 'target': 'real',
                                           'timestamp_s': state['timestamp_s']},
                                'command': 'user_return_home', 'collision_checked': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    import rospy
    import rospkg
    import yaml
    from controller_manager_msgs.srv import ListControllers, LoadController, SwitchController
    from ros_bridge import CONTROLLER, StateCache, assert_runtime, check_feedback, play

    rospy.init_node('visuo_return_home', anonymous=True, disable_signals=True)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人 IP 与已确认的 03 号不符')
    reader = StateCache(rospy, 'panda_2')
    initial = reader.wait(rospy)
    start = time.monotonic()
    samples = []
    while time.monotonic() - start < 0.6:
        state = reader.snapshot()
        q = check_feedback(state)
        if max(abs(v) for v in state['dq_rad_s']) > 0.02:
            raise RuntimeError('机械臂尚未静止')
        samples.append(q)
        time.sleep(0.025)
    if np.max(np.ptp(samples, axis=0)) > 0.001:
        raise RuntimeError('机械臂位置仍在变化')
    base = '/panda_2/controller_manager/'
    rospy.wait_for_service(base + 'list_controllers', timeout=5)
    listing = rospy.ServiceProxy(base + 'list_controllers', ListControllers)
    controllers = listing().controller
    if any(c.state == 'running' and c.name != 'franka_state_controller' for c in controllers):
        raise RuntimeError('已有其他运行中的控制器，本次不切换')
    initial = reader.snapshot()
    check_feedback(initial)
    plan = make_plan(initial)
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = args.output / 'plan.json'
    plan_path.write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    summary = {'target_rad': TARGET, 'initial_rad': initial['q_rad'],
               'duration_s': plan['waypoints'][-1]['time_s'],
               'peak_command_velocity_limit_rad_s': 0.06,
               'execute_requested': args.execute, 'completed': False}
    summary_path = args.output / 'summary.json'

    def save():
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')

    save()
    print('目标:', TARGET, flush=True)
    print('预计回位时间: {:.1f} 秒；峰值目标速度 <= 0.06 rad/s'.format(summary['duration_s']), flush=True)
    if not args.execute:
        print('只读预检完成，没有启动控制器或发布命令。', flush=True)
        return

    try:
        check_realtime_config(rospy.get_param('/panda_2/franka_control/realtime_config', 'enforce'))
    except RuntimeError as exc:
        summary['error'] = str(exc)
        save()
        raise

    switch = rospy.ServiceProxy(base + 'switch_controller', SwitchController)
    start_attempted = False
    try:
        if not any(c.name == CONTROLLER for c in controllers):
            package = Path(rospkg.RosPack().get_path('franka_example_controllers'))
            config = yaml.safe_load((package / 'config/franka_example_controllers.yaml').read_text().replace('$(arg arm_id)', 'panda_2'))
            rospy.set_param('/panda_2/' + CONTROLLER, config[CONTROLLER])
            if not rospy.ServiceProxy(base + 'load_controller', LoadController)(CONTROLLER).ok:
                raise RuntimeError('跟踪控制器加载失败')
        # Only stop this controller in cleanup; never stop unrelated controllers.
        start_attempted = True
        if not switch(start_controllers=[CONTROLLER], stop_controllers=[], strictness=2,
                      start_asap=True, timeout=5.0).ok:
            raise RuntimeError('跟踪控制器启动失败；未执行恢复或重试')
        play_args = SimpleNamespace(trajectory=plan_path, arm_id='panda_2', target='real',
                                    output=args.output / 'execution', execute=True, rate=50)
        play(play_args, rospy, reader, reader.wait(rospy))
        final = reader.snapshot()
        check_feedback(final)
        summary['final_rad'] = final['q_rad']
        summary['max_error_rad'] = float(np.max(np.abs(joints(final['q_rad']) - joints(TARGET))))
        summary['completed'] = summary['max_error_rad'] <= 0.02
    except BaseException as exc:
        summary['error'] = str(exc)
        raise
    finally:
        if start_attempted:
            try:
                summary['controller_stopped'] = bool(switch(
                    start_controllers=[], stop_controllers=[CONTROLLER], strictness=1,
                    start_asap=True, timeout=3.0).ok)
                if not summary['controller_stopped']:
                    print('控制器停止请求未成功，请使用现场停止装置。', flush=True)
            except Exception as exc:
                summary['stop_error'] = str(exc)
                print('无法确认控制器停止，请使用现场停止装置。', flush=True)
        save()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
