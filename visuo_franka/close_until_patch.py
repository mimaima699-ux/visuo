#!/usr/bin/env python3
"""One session: close the gripper, gently press, hold and save tactile patches."""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from close_patch_policy import (PatchQuality, checked_packet, metrics, force_reason,
                                MIN_WIDTH_M, MAX_CLOSURE_M, MAX_AFTER_CONTACT_M, safety_config)
from gripper_probe import GripperActions, RobotMonitor
from ros_bridge import assert_runtime
from tactile_core import atomic_json, read_tactile


def run(monitor, actions, tactile, output, robot_file, health=lambda: None,
        clock=time.monotonic, pause=time.sleep):
    initial = monitor.snapshot()
    reference = np.asarray(initial['q_rad'])
    first = read_tactile(tactile, now=clock())
    session = first['session_id']
    checked_packet(first, clock(), session)
    lower = max(MIN_WIDTH_M, initial['width_m']-MAX_CLOSURE_M)
    if lower >= initial['width_m']-1e-5:
        raise RuntimeError('当前开口已到20mm下限；未闭合')
    initial_metrics = metrics(first)
    quality = PatchQuality()
    quality.update(first)
    began = clock()
    last_seq, seq_at = first['sequence'], began
    contact_width = initial['width_m'] if any(v['count'] for v in initial_metrics.values()) else None
    steps, commanded, stopped = 0, False, False
    state, packet = initial, first
    summary = dict(completed=False, stop_confirmed=False, arm_commanded=False,
                   min_width_m=lower, first_contact_width_m=contact_width)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'plan.json', dict(initial_robot=initial, lower_width_m=lower,
        max_closure_m=MAX_CLOSURE_M, max_after_contact_m=MAX_AFTER_CONTACT_M,
        coarse_goal_step_m=.001, search_speed_m_s=.0005, pressure_speed_m_s=.0002,
        target_taxels_per_side=1, target_frames_per_side=3, target_frames=12, target_span_s=2.5,
        capture_during_press=True, safety_limits=safety_config(),
        geometry_calibrated=False, full_object_pose_available=False))
    with (output/'events.jsonl').open('x') as stream:
        def log(kind, **extra):
            row = dict(type=kind, timestamp_s=time.time(), robot=state, tactile=packet, **extra)
            stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()

        def observe(collecting=True):
            nonlocal state, packet, last_seq, seq_at, contact_width
            health()
            state = monitor.snapshot(reference)
            atomic_json(robot_file, state)
            packet = read_tactile(tactile, now=clock(), expected_session=session)
            checked_packet(packet, clock(), session)
            if packet['sequence'] < last_seq:
                raise RuntimeError('触觉序号倒退')
            if packet['sequence'] > last_seq:
                last_seq, seq_at = packet['sequence'], clock()
            if clock()-seq_at > .5:
                raise RuntimeError('触觉停止更新')
            if clock()-began > 150:
                raise RuntimeError('本轮150秒到限')
            if not lower-.00015 <= state['width_m'] <= initial['width_m']+.00015:
                raise RuntimeError('夹爪开口越界')
            if not np.allclose(state['F_T_EE'], initial['F_T_EE'], atol=1e-6):
                raise RuntimeError('工具坐标改变')
            m = metrics(packet)
            # Resultant alone may drift: switch to pressure mode only on a rise
            # above the initial reading, or on a genuinely active spatial taxel.
            near = any(v['count'] or v['resultant_n'] >= initial_metrics[k]['resultant_n']+.3
                       for k,v in m.items())
            event = packet.get('stop_event')
            if event and event['tactile']['sequence'] > first['sequence']:
                old = metrics(event['tactile'])
                near = near or any(v['count'] or v['resultant_n'] >= initial_metrics[k]['resultant_n']+.3
                                   for k,v in old.items())
            if near and contact_width is None:
                contact_width = state['width_m']
                print('检测到初始接触，降速至0.2mm/s，接触后总开口最多再减小3mm。', flush=True)
                log('first_contact')
            if contact_width is not None and state['width_m'] < max(lower,contact_width-MAX_AFTER_CONTACT_M)-.00015:
                raise RuntimeError('接触后的额外闭合行程越界')
            fresh = packet['sequence'] > quality.last_collected_sequence
            good = quality.update(packet, collecting=collecting)
            if collecting and fresh and good:
                log('press_sample', accepted=True, phase='closing_or_stopped')
            return m

        def stop_motion():
            nonlocal stopped
            actions.stop()
            stopped = True
            # StopAction success is independent from the old MoveAction result.
            # Do not start another move until that old action is terminal.
            deadline = clock()+1.
            while not actions.done():
                observe()
                if clock() >= deadline:
                    raise RuntimeError('停止后上一move未结束，禁止发送下一动作')
                pause(.01)
            log('hardware_stop', stop_confirmed=True, action=actions.report())

        def settle():
            start = clock(); width = state['width_m']
            while True:
                observe()
                if abs(state['width_m']-width) > .00002:
                    start, width = clock(), state['width_m']
                if clock()-start >= .3 and packet['sample_started_monotonic_s'] >= start+.3:
                    return
                pause(.01)

        def collect(reason):
            print('停止继续闭合，保持采样：'+reason, flush=True)
            start = clock(); last = -1
            while clock()-start <= 5.:
                observe()
                if packet['sequence'] != last:
                    last = packet['sequence']
                    good = quality.update(packet, collecting=True)
                    log('contact_sample', accepted=good)
                    print('采样：13={}点，17={}点；累计接触帧={}/12。'.format(
                        len(metrics(packet)['13']['active']), len(metrics(packet)['17']['active']),
                        quality.accepted), flush=True)
                if quality.complete:
                    return 'patch_target_reached'
                pause(.02)
            return 'partial_patch_'+reason

        try:
            while True:
                m = observe()
                pressure = force_reason(packet, soft=True)
                if quality.confirmed or pressure:
                    # Stop even if contact was already present at entry.
                    commanded = True
                    stop_motion(); settle()
                    reason = collect(pressure or 'both_sides_responded_hold_width')
                    break
                bound = lower if contact_width is None else max(lower, contact_width-MAX_AFTER_CONTACT_M)
                if state['width_m'] <= bound+.00015:
                    commanded = True
                    stop_motion(); settle()
                    reason = collect('closure_bound')
                    break
                if steps >= 100:
                    raise RuntimeError('最多100次闭合指令到限')
                speed = .0005 if contact_width is None else .0002
                actions.speed = speed
                before = state['width_m']
                # Move tolerance may cause an early successful end. Always use
                # measured width; never increase the target to compensate it.
                goal = max(bound, before-.001)
                was_contact = contact_width is not None
                print('自动闭合 {:.3f} → {:.3f}mm，速度 {:.1f}mm/s。'.format(before*1000,goal*1000,speed*1000),flush=True)
                commanded, stopped = True, False
                actions.close_to(goal); steps += 1
                step_start = clock(); terminal = None
                interrupted = False
                while True:
                    m = observe()
                    if (force_reason(packet, soft=True) or quality.confirmed or
                            (not was_contact and contact_width is not None) or
                            (was_contact and before-state['width_m'] >= .00025)):
                        stop_motion(); interrupted = True
                        break
                    if clock()-step_start > 8:
                        raise RuntimeError('夹爪单步8秒超时')
                    if actions.done():
                        report = actions.report()
                        if terminal is None:
                            terminal = clock()
                        if report['result_received']:
                            if not actions.succeeded():
                                raise RuntimeError('夹爪move失败：'+str(report))
                            break
                        if clock()-terminal > .5:
                            raise RuntimeError('夹爪结果丢失')
                    pause(.01)
                settle()
                log('step_result', interrupted=interrupted, goal_width_m=goal,
                    actual_closure_m=before-state['width_m'], action=actions.report())
                if not interrupted and before-state['width_m'] < .00003:
                    # Obstruction or Move tolerance: save partial evidence, never
                    # force grasp or silently issue a deeper compensation goal.
                    stop_motion()
                    reason = collect('no_progress')
                    break
            summary.update(completed=quality.complete, reason=reason)
        except BaseException as exc:
            summary['error'] = str(exc) or type(exc).__name__
            raise
        finally:
            if commanded:
                try:
                    actions.stop()
                    summary['stop_confirmed'] = True
                except BaseException as exc:
                    summary['stop_error'] = str(exc)
                    print('未确认夹爪停止，请使用现场停止装置。', flush=True)
            summary.update(quality=quality.report(), steps=steps, first_contact_width_m=contact_width,
                           final_width_m=state['width_m'], actual_closure_m=initial['width_m']-state['width_m'])
            atomic_json(output/'summary.json', summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tactile','robot-state','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    import rospy
    from controller_manager_msgs.srv import ListControllers
    rospy.init_node('close_until_tactile_patch', anonymous=True, disable_signals=True)
    def interrupt(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人IP不符')
    service = '/panda_2/controller_manager/list_controllers'
    rospy.wait_for_service(service, timeout=5)
    listing = rospy.ServiceProxy(service, ListControllers)
    checked_at = [0.]
    def health():
        if rospy.is_shutdown():
            raise RuntimeError('ROS关闭')
        if time.monotonic()-checked_at[0] >= .5:
            if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
                raise RuntimeError('出现其他机械臂运动控制器')
            checked_at[0] = time.monotonic()
    if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
        raise RuntimeError('其他机械臂控制器正在运行，不能同时闭合采点')
    monitor = RobotMonitor(rospy, 'panda_2'); monitor.wait()
    packet = read_tactile(args.tactile)
    checked_packet(packet, time.monotonic(), packet['session_id'])
    robot = monitor.snapshot(); atomic_json(args.robot_state, robot)
    print('预检：开口{:.2f}mm，最低{:.2f}mm；小物体每侧至少1点、各3帧，累计12帧/2.5秒；加压时直接采集。'.format(
        robot['width_m']*1000,max(MIN_WIDTH_M,robot['width_m']-MAX_CLOSURE_M)*1000),flush=True)
    if not args.execute:
        print('只读预检完成。',flush=True); return
    actions = GripperActions(rospy, 'panda_2', .0005)
    try:
        run(monitor, actions, args.tactile, args.output, args.robot_state, health=health)
    finally:
        rospy.signal_shutdown('patch capture finished')


if __name__ == '__main__':
    main()
