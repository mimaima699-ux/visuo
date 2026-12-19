#!/usr/bin/env python3
"""One session: close the gripper, gently press, hold and save tactile patches."""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from close_patch_policy import (PatchQuality, checked_packet, metrics, force_reason,
                                MIN_WIDTH_M, MAX_CLOSURE_M, MAX_AFTER_CONTACT_M, safety_config,
                                checked_pressure_target, pressure_stop_reason, pressure_target_config,
                                current_pressure_target, force_limit_diagnostic)
from gripper_probe import GripperActions, RobotMonitor
from ros_bridge import assert_runtime
from tactile_core import atomic_json, read_tactile


def run(monitor, actions, tactile, output, robot_file, health=lambda: None,
        clock=time.monotonic, pause=time.sleep, continuous=False, press_to_force=False,
        bilateral_pressure=False, bilateral_contact=False):
    if bilateral_contact and press_to_force:
        raise ValueError('--bilateral-contact与--press-to-force不能同时使用')
    if bilateral_pressure and not press_to_force:
        raise ValueError('--bilateral-pressure需要--press-to-force')
    initial = monitor.snapshot()
    reference = np.asarray(initial['q_rad'])
    first = read_tactile(tactile, now=clock())
    session = first['session_id']
    checked_packet(first, clock(), session)
    target_mode = press_to_force or bilateral_contact
    if target_mode:
        checked_pressure_target(first, bilateral_pressure, bilateral_contact)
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
                   min_width_m=lower, first_contact_width_m=contact_width,
                   press_to_force=press_to_force, bilateral_pressure=bilateral_pressure,
                   bilateral_contact=bilateral_contact, bilateral_contact_confirmed=False,
                   completion_criterion='three_consecutive_bilateral_contact_samples' if bilateral_contact else 'patch_quality_and_selected_pressure_target',
                   pressure_target_reached=False, pressure_limit_reached=False)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'plan.json', dict(initial_robot=initial, lower_width_m=lower,
        max_closure_m=MAX_CLOSURE_M, max_after_contact_m=MAX_AFTER_CONTACT_M,
        coarse_goal_step_m=.001, search_speed_m_s=.0005, pressure_speed_m_s=.0002,
        closure_mode='continuous_slow' if continuous else 'stepped',
        effective_search_speed_m_s=.0002 if continuous else .0005,
        pause_after_each_step=not continuous,
        stop_on_bilateral_response=not press_to_force,
        completion_criterion=summary['completion_criterion'],
        bilateral_contact_confirmation_frames=3 if bilateral_contact else None,
        pressure_target=pressure_target_config(bilateral_pressure, bilateral_contact) if target_mode else None,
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
            if target_mode:
                checked_pressure_target(packet, bilateral_pressure, bilateral_contact)
                target_reason = pressure_stop_reason(packet, first['sequence'], bilateral_pressure, bilateral_contact)
                if target_reason:
                    summary.setdefault('pressure_stop_reason', target_reason)
                    if target_reason.startswith('pressure_target_'):
                        summary.update(pressure_limit_reached=True, pressure_stop_reason=target_reason)
                        limit = packet.get('pressure_limit_event')
                        summary['pressure_limit_diagnostic'] = (
                            limit.get('diagnostic', dict(reason=limit['reason'], metrics=limit['metrics'])) if limit is not None and
                            limit['sequence'] >= first['sequence'] else
                            force_limit_diagnostic(packet, target_reason))
                event = packet['pressure_target_event']
                crossing = current_pressure_target(packet, bilateral_pressure, bilateral_contact)
                if crossing and not bilateral_contact:
                    event = dict(crossing, sequence=packet['sequence'], session_id=session,
                                 sample_finished_monotonic_s=packet['sample_finished_monotonic_s'])
                if event is not None and event['sequence'] >= first['sequence']:
                    summary.update(pressure_target_reached=True, pressure_target_event=event)
                    if bilateral_contact and len(event['confirmation_samples']) >= 3:
                        summary.update(bilateral_contact_confirmed=True, bilateral_contact_event=event)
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
                print(('检测到初始触觉响应（尚未确认双侧夹住），保持0.2mm/s，' if continuous else
                       '检测到初始触觉响应（尚未确认双侧夹住），降速至0.2mm/s，')+
                      '接触后总开口最多再减小3mm，仍受本轮最低开口限制。', flush=True)
                log('first_contact')
            if contact_width is not None and state['width_m'] < max(lower,contact_width-MAX_AFTER_CONTACT_M)-.00015:
                raise RuntimeError('接触后的额外闭合行程越界')
            fresh = packet['sequence'] > quality.last_collected_sequence
            good = quality.update(packet, collecting=collecting)
            if collecting and fresh and good:
                log('press_sample', accepted=True, phase='closing_or_stopped')
            return m

        def stop_pressing():
            if target_mode:
                return pressure_stop_reason(packet, first['sequence'], bilateral_pressure, bilateral_contact)
            return force_reason(packet, soft=True) or (
                'both_sides_responded_hold_width' if quality.confirmed else None)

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
            if summary.get('pressure_limit_diagnostic'):
                print('独立力限保护：'+json.dumps(summary['pressure_limit_diagnostic'], ensure_ascii=False), flush=True)
            start = clock(); last = -1
            while clock()-start <= 5.:
                observe()
                if packet['sequence'] != last:
                    last = packet['sequence']
                    good = quality.update(packet, collecting=True)
                    log('contact_sample', accepted=good)
                    text = '采样：13={}点，17={}点；累计接触帧={}。'.format(
                        len(metrics(packet)['13']['active']), len(metrics(packet)['17']['active']),
                        quality.accepted)
                    if bilateral_contact:
                        event = summary.get('bilateral_contact_event', summary.get('pressure_target_event', {}))
                        text += '双侧连续确认={}/3；采样质量另行记录。'.format(len(event.get('confirmation_samples', [])))
                    else:
                        text += '目标累计12帧。'
                    print(text, flush=True)
                if bilateral_contact and summary['pressure_limit_reached']:
                    return 'protective_stop'
                if (bilateral_contact and summary['bilateral_contact_confirmed'] and
                        (quality.complete or clock()-start >= 2.5)):
                    return 'bilateral_contact_confirmed'
                if not bilateral_contact and quality.complete:
                    return 'patch_target_reached'
                pause(.02)
            return 'partial_patch_'+reason

        try:
            while True:
                m = observe()
                pressure = stop_pressing()
                if pressure:
                    # Stop even if contact was already present at entry.
                    commanded = True
                    stop_motion(); settle()
                    reason = collect(pressure)
                    break
                bound = lower if contact_width is None else max(lower, contact_width-MAX_AFTER_CONTACT_M)
                if state['width_m'] <= bound+.00015:
                    commanded = True
                    stop_motion(); settle()
                    reason = collect('closure_bound')
                    break
                if steps >= 100:
                    raise RuntimeError('最多100次闭合指令到限')
                speed = .0002 if continuous or contact_width is not None else .0005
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
                    if (stop_pressing() or
                            (not continuous and ((not was_contact and contact_width is not None) or
                             (was_contact and before-state['width_m'] >= .00025)))):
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
                if continuous and not interrupted:
                    # Wait only for a source sample received after the completed
                    # action. Do not confuse cached width with a stalled move.
                    finished = clock()
                    while state['gripper_received_monotonic_s'] <= finished:
                        pause(.01)
                        observe()
                        if clock()-finished > .5:
                            raise RuntimeError('动作完成后未收到新的夹爪开口')
                else:
                    settle()
                log('step_result', interrupted=interrupted, goal_width_m=goal,
                    actual_closure_m=before-state['width_m'], action=actions.report())
                if not interrupted and before-state['width_m'] < .00003:
                    # Obstruction or Move tolerance: save partial evidence, never
                    # force grasp or silently issue a deeper compensation goal.
                    stop_motion()
                    reason = collect('no_progress')
                    break
            complete = quality.complete
            if bilateral_contact:
                complete = summary['bilateral_contact_confirmed'] and not summary['pressure_limit_reached']
                if summary['pressure_limit_reached']:
                    reason = 'protective_stop_'+summary['pressure_stop_reason']
                elif not complete:
                    reason = 'partial_patch_bilateral_contact_unconfirmed'
            if bilateral_pressure:
                complete = (complete and summary['pressure_target_reached'] and
                            not summary['pressure_limit_reached'])
                if not complete and reason == 'patch_target_reached':
                    reason = 'partial_patch_'+summary.get('pressure_stop_reason', 'bilateral_target_not_reached')
            summary.update(completed=complete, reason=reason)
        except BaseException as exc:
            summary['error'] = str(exc) or type(exc).__name__
            summary['diagnostic'] = getattr(exc, 'diagnostic', None)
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
    p.add_argument('--continuous-close', action='store_true')
    p.add_argument('--press-to-force', action='store_true',
                   help='双侧响应后仍缓慢加压，任一点法向变化达到1.0停加深；现解码单位')
    p.add_argument('--bilateral-pressure', action='store_true',
                   help='配合--press-to-force：两侧峰值中较小者达到1.1才达标；任一侧1.2停加深')
    p.add_argument('--bilateral-contact', action='store_true',
                   help='单侧响应继续；同帧双侧有效点立即停加深，连续3新帧确认，不要求1.1')
    args = p.parse_args()
    if args.bilateral_pressure and not args.press_to_force:
        p.error('--bilateral-pressure需要--press-to-force')
    if args.bilateral_contact and args.press_to_force:
        p.error('--bilateral-contact与--press-to-force不能同时使用')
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
    if args.press_to_force or args.bilateral_contact:
        checked_pressure_target(packet, args.bilateral_pressure, args.bilateral_contact)
    robot = monitor.snapshot(); atomic_json(args.robot_state, robot)
    print('预检：开口{:.2f}mm，最低{:.2f}mm；小物体每侧至少1点、各3帧，累计12帧/2.5秒；加压时直接采集。'.format(
        robot['width_m']*1000,max(MIN_WIDTH_M,robot['width_m']-MAX_CLOSURE_M)*1000),flush=True)
    if args.bilateral_contact:
        print('双侧接触模式：单侧响应继续慢夹；同帧两侧各有≥max(0.3,噪声门限)有效点即停加深，'
              '连续3新帧确认；不要求两侧1.1。独立力限及行程/通信保护保留，现解码单位未独立标定N。', flush=True)
    elif args.bilateral_pressure:
        print('双侧加压：min(两侧各自最大测点法向变化)≥1.1才达标；单侧先响应仍慢夹，'
              '任一侧测点≥1.2停止加深、≥1.5硬中止；有效点≥max(0.3,噪声门限)。'
              '均为现解码单位，未独立标定N；原合力及行程限制保留。', flush=True)
    elif args.press_to_force:
        print('加压采点：有效点≥max(0.3,空载噪声门限)，任一侧单点法向变化≥1.0即停止加深；'
              '均为现解码单位、未独立标定N，原合力与行程限制仍可能先触发。', flush=True)
    if not args.execute:
        print('只读预检完成。',flush=True); return
    actions = GripperActions(rospy, 'panda_2', .0005)
    try:
        run(monitor, actions, args.tactile, args.output, args.robot_state, health=health,
            continuous=args.continuous_close, press_to_force=args.press_to_force,
            bilateral_pressure=args.bilateral_pressure, bilateral_contact=args.bilateral_contact)
    finally:
        rospy.signal_shutdown('patch capture finished')


if __name__ == '__main__':
    main()
