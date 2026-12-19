#!/usr/bin/env python3
"""Capture raw ROS robot states at high rate, without a motion controller."""
import argparse
import json
from pathlib import Path
import signal
import threading
import time

from tactile_core import atomic_json

STATE_CONTROLLER = 'franka_state_controller'
STATE_TYPE = 'franka_control/FrankaStateController'


def check_state_only(controllers):
    if any(c.state == 'running' and c.name != STATE_CONTROLLER for c in controllers):
        raise RuntimeError('检测到其他运行控制器；只读采集不停止或启动它们')
    state = next((c for c in controllers if c.name == STATE_CONTROLLER), None)
    if state is not None and state.type != STATE_TYPE:
        raise RuntimeError('状态控制器类型不符，拒绝更改')
    return state


def with_high_rate(listing, stop, unload, load, start, get_rate, set_rate, capture):
    """Reload only the read-only state publisher, restoring even after failure."""
    state = check_state_only(listing())
    if state is None or state.state != 'running':
        raise RuntimeError('原状态发布器未运行；不自动建立新接口')
    original = get_rate()
    if not isinstance(original, (float, int)) or not 0 < original <= 1000:
        raise RuntimeError('原状态发布频率无效')
    summary = dict(motion_controller_started=False, gripper_commanded=False,
                   original_publish_rate_hz=original, requested_publish_rate_hz=1000.,
                   state_publisher_restored=False, completed=False)
    def reload_publisher():
        current = check_state_only(listing())
        if current is not None:
            if current.state == 'running' and not stop():
                raise RuntimeError('只读状态发布器停止失败')
            if not unload():
                raise RuntimeError('只读状态发布器卸载失败')
        if not load():
            raise RuntimeError('只读状态发布器加载失败')
        if not start():
            raise RuntimeError('只读状态发布器启动失败')
        current = check_state_only(listing())
        if current is None or current.state != 'running':
            raise RuntimeError('状态发布器运行未确认')
    failure = None
    try:
        set_rate(1000.)
        reload_publisher()
        summary['capture'] = capture()
        summary['completed'] = True
    except BaseException as exc:
        failure = exc
        summary['error'] = str(exc) or type(exc).__name__
    finally:
        try:
            # Restore the original parameter and actual publisher instance.
            # Never stop another controller that appeared during recording.
            set_rate(original)
            reload_publisher()
            summary['state_publisher_restored'] = True
        except BaseException as exc:
            summary.update(completed=False, restore_error=str(exc) or type(exc).__name__)
            if failure is None:
                failure = exc
    if failure is not None:
        failure.passive_summary = summary
        raise failure
    return summary


def timing_report(rows):
    stamps = [r['robot_time_s'] for r in rows]
    if len(stamps) < 2:
        raise RuntimeError('高速记录少于两个不同来源帧')
    steps = [b-a for a,b in zip(stamps, stamps[1:])]
    if any(step <= 0 for step in steps):
        raise RuntimeError('机器人来源时刻重复或倒退')
    span = stamps[-1]-stamps[0]
    expected = round(span/.001)+1
    return dict(unique_source_frames=len(rows), robot_source_span_s=span,
                observed_rate_hz=(len(rows)-1)/span, expected_1ms_frames=expected,
                missing_1ms_frames=max(0, expected-len(rows)),
                max_source_gap_s=max(steps),
                intervals_above_1_5ms=sum(step > .0015 for step in steps),
                all_source_intervals_1ms=all(abs(step-.001) < .0001 for step in steps),
                requested_rate_is_not_a_sampling_guarantee=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    probe = args.output/'.passive_write_probe'
    with probe.open('x') as stream: stream.write('ok')
    probe.unlink()
    import rospy
    from controller_manager_msgs.srv import ListControllers, LoadController, UnloadController, SwitchController
    from franka_msgs.msg import FrankaState
    from ros_bridge import assert_runtime
    rospy.init_node('visuo_passive_speed', anonymous=True, disable_signals=True)
    def interrupt(*_): raise KeyboardInterrupt()
    signal.signal(signal.SIGINT, interrupt); signal.signal(signal.SIGTERM, interrupt)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人IP不符')
    base = '/panda_2/controller_manager/'
    list_service = rospy.ServiceProxy(base+'list_controllers', ListControllers)
    listing = lambda: list_service().controller
    switch = rospy.ServiceProxy(base+'switch_controller', SwitchController)
    loading = rospy.ServiceProxy(base+'load_controller', LoadController)
    unloading = rospy.ServiceProxy(base+'unload_controller', UnloadController)
    key = '/panda_2/franka_state_controller/publish_rate'
    rows, callback_errors = [], []
    callback_lock = threading.Lock()
    collecting = [True]
    def capture():
        def callback(msg):
            with callback_lock:
                if callback_errors or not collecting[0]:
                    return
                receive(msg)
        def receive(msg):
            try:
                if len(rows) >= 8000:
                    raise RuntimeError('只读高速记录容量超限')
                if rows and msg.time <= rows[-1]['robot_time_s']:
                    if msg.time == rows[-1]['robot_time_s']:
                        return
                    raise RuntimeError('机器人来源时刻倒退')
                if msg.robot_mode != 1:
                    raise RuntimeError('只读高速记录期间机器人不再处于IDLE')
                rows.append(dict(robot_time_s=msg.time, received_monotonic_s=time.monotonic(),
                    ros_stamp_s=msg.header.stamp.to_sec(), source_sequence=msg.header.seq,
                    robot_mode=int(msg.robot_mode), q_rad=list(msg.q), dq_rad_s=list(msg.dq),
                    theta_rad=list(msg.theta), dtheta_rad_s=list(msg.dtheta),
                    measured_torque_nm=list(msg.tau_J), commanded_torque_nm=list(msg.tau_J_d),
                    O_T_EE=list(msg.O_T_EE), F_T_EE=list(msg.F_T_EE),
                    m_ee_kg=msg.m_ee, m_load_kg=msg.m_load, m_total_kg=msg.m_total,
                    F_x_Ctotal_m=list(msg.F_x_Ctotal)))
            except BaseException as exc:
                callback_errors.append(str(exc) or type(exc).__name__)
        subscriber = rospy.Subscriber('/panda_2/franka_state_controller/franka_states', FrankaState,
                                      callback, queue_size=2000, buff_size=8*1024*1024, tcp_nodelay=True)
        try:
            began = time.monotonic()
            first_received = None
            while True:
                now = time.monotonic()
                if rows and first_received is None: first_received = rows[0]['received_monotonic_s']
                if first_received is not None and now-first_received >= 5.: break
                if now-began > 7.: raise RuntimeError('2秒内未开始持续更新的机器人状态记录')
                if rospy.is_shutdown(): raise RuntimeError('ROS关闭，只读记录中止')
                if callback_errors: raise RuntimeError(callback_errors[0])
                current = check_state_only(listing())
                if current is None or current.state != 'running':
                    raise RuntimeError('记录期间状态发布器停止')
                time.sleep(.05)
        finally:
            with callback_lock: collecting[0] = False
            subscriber.unregister()
        if callback_errors: raise RuntimeError(callback_errors[0])
        report = timing_report(rows)
        if report['robot_source_span_s'] < 4.5:
            raise RuntimeError('机器人来源时间跨度不足4.5秒；保留原始帧，不认定完成5秒记录')
        return report
    summary = dict(completed=False, motion_controller_started=False, gripper_commanded=False)
    try:
        summary.update(with_high_rate(listing,
            lambda: switch(start_controllers=[],stop_controllers=[STATE_CONTROLLER],strictness=2,
                           start_asap=True,timeout=2.).ok,
            lambda: unloading(STATE_CONTROLLER).ok, lambda: loading(STATE_CONTROLLER).ok,
            lambda: switch(start_controllers=[STATE_CONTROLLER],stop_controllers=[],strictness=2,
                           start_asap=True,timeout=2.).ok,
            lambda: rospy.get_param(key, 40.), lambda rate:rospy.set_param(key, rate), capture))
    except BaseException as exc:
        summary.update(getattr(exc, 'passive_summary', dict(error=str(exc) or type(exc).__name__)))
        raise
    finally:
        # Write after restoring the publisher, never in a robot update callback.
        with (args.output/'raw_states.jsonl').open('x') as stream:
            for row in rows: stream.write(json.dumps(row, allow_nan=False)+'\n')
        atomic_json(args.output/'summary.json', summary)
        print(json.dumps(summary,ensure_ascii=False),flush=True)
        rospy.signal_shutdown('passive robot speed capture finished')


if __name__ == '__main__':
    main()
