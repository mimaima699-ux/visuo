#!/usr/bin/env python3
"""Autonomous fixed-aperture tactile translations. Never commands the gripper."""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from arm_unload import ArmUnloadProof
from close_patch_policy import checked_packet, checked_pressure_target, metrics, pressure_stop_reason
from control_recording import QueuedRecorder
from exploration_recording import ExplorationRecorder
from fixed_aperture_arm import segment
from fixed_aperture_policy import require_fixed_hand, checked_action
from gripper_probe import ArmMotionGuard, RobotMonitor
from hold_qualification import check_stop_trace, observe_idle, qualification
from translation_qualification import (checked_hold_proof, checked_translation_proof, translation_plan,
                                      qualification as translation_qualification)
from return_home import check_realtime_config
from ros_bridge import assert_runtime
from tactile_core import atomic_json, read_tactile
from tactile_scan_policy import require_unloaded
from static_hold import capture_reference
from trajectory import transform, rotation_distance


def exploration_loop(origin, read_state, read_packet, decide, move, record,
                     clock=time.monotonic):
    """No action count is a success condition. Only the estimator can converge."""
    began, episode = clock(), 0
    release_guard, previous = None, None
    while clock()-began < 600:
        state = read_state()
        require_fixed_hand(state, origin)
        packet = read_packet()
        if release_guard is None:
            require_unloaded(packet, clock(), packet['session_id'])
        else:
            release_guard.require(packet, clock())
        decision = decide(previous, state, release_guard)
        record('decision', decision=decision)
        if decision['action'] == 'stop':
            converged = (decision.get('complete') is True and
                         decision.get('full_object_pose_available') is True and
                         decision.get('reason') == 'pose_precision_reached')
            return dict(completed=converged, reason=decision['reason'],
                full_object_pose_available=converged,
                gripper_commanded=False, fixed_width_m=origin['width_m'], episodes=episode,
                final_decision=decision)
        waypoint, direction, endpoint = checked_action(decision, origin, read_state())
        report = dict(completed=False, unloaded=False, stop_confirmed=False,
                      continuous_controller=True, phase_settled=False)
        try:
            transfer = move(waypoint[:3, 3], episode, 'transfer', release_guard, None)
            if not transfer.get('phase_settled') or not transfer.get('completed'):
                raise RuntimeError('换位未稳定，不试探')
            probe = move(endpoint, episode, 'probe', release_guard, None)
            if not probe.get('phase_settled') or not probe.get('completed'):
                raise RuntimeError('接触试探未稳定，不退离')
            report['contact_pose_base'] = probe['final_robot']['O_T_EE']
            if probe['contact']:
                # Both sides loaded cannot in general be unloaded by a pure
                # translation at fixed width. Never guess a retreat through it.
                sides = {k for p,_ in probe['samples'] for k,v in metrics(p).items() if v['count']}
                if len(sides) != 1:
                    raise RuntimeError('双侧已受力，固定开口平移不能保证卸载；停止并保留接触')
                proof = ArmUnloadProof(probe['samples'], probe['final_robot'], -direction)
                retreat_target = transform(probe['final_robot']['O_T_EE'])[:3, 3]-direction*.0007
                retreat = move(retreat_target, episode, 'retreat', None, proof)
                if not retreat.get('phase_settled') or not retreat.get('completed') or not retreat.get('unloaded'):
                    raise RuntimeError('机械臂退离未稳定或卸载未确认，不继续选点')
                release_guard = proof
            else:
                # An empty sweep cannot establish a new residual reference.
                current = read_packet()
                if release_guard is None:
                    require_unloaded(current, clock(), packet['session_id'])
                else:
                    release_guard.require(current, clock())
            report.update(completed=True, phase_settled=True, unloaded=True,
                          final_robot=read_state(), contact=probe['contact'])
        except BaseException as exc:
            report['error'] = str(exc) or type(exc).__name__
            failed = getattr(exc, 'segment_result', None)
            if failed is not None:
                report.update(stop_confirmed=failed.get('stop_confirmed') is True,
                              failed_segment={k:v for k,v in failed.items() if k != 'samples'})
            raise
        finally:
            record('episode_result', index=episode, result=report)
        previous, episode = episode, episode+1
    return dict(completed=False, reason='600_second_budget_exhausted', episodes=episode,
                gripper_commanded=False, full_object_pose_available=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tactile', 'robot-state', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--path-clear', action='store_true')
    parser.add_argument('--hold-check', action='store_true',
                        help='只检查原位保持3秒，不调用规划器、不接触或换点')
    parser.add_argument('--windowed-speed-guard', action='store_true')
    parser.add_argument('--hold-margin', action='store_true')
    parser.add_argument('--handoff-check', action='store_true')
    parser.add_argument('--translation-check', action='store_true')
    parser.add_argument('--hold-proof', type=Path)
    a = parser.parse_args()
    if a.handoff_check and (not a.hold_margin or not Path('/workspace/calibration_handoff/.tactile_handoff_v10').is_file()):
        parser.error('停机交接检查只允许v10镜像和独立原位补偿检查')
    if a.hold_margin and (not a.hold_check or not a.windowed_speed_guard or a.translation_check
                          or a.hold_proof is not None):
        parser.error('独立补偿限值必须与原位窗口检查同时使用，不能用于平移或探索')
    if a.hold_margin and not Path('/workspace/calibration_handoff/.tactile_stationary_margin_v8').is_file():
        parser.error('缺少v8独立保持检查镜像')
    if a.translation_check and (a.hold_check or a.windowed_speed_guard or a.hold_proof is None):
        parser.error('平移检查需要--hold-proof，不能与原位或窗口模式混用')
    if a.windowed_speed_guard and not a.hold_check:
        parser.error('窗口速度判据只允许--hold-check，不允许自主探索')
    if a.execute and not a.path_clear:
        parser.error('执行需要--path-clear：固定物体、手离开、起点半径3mm及整个夹爪/线缆空间确认')
    import rospy
    from controller_manager_msgs.srv import ListControllers
    rospy.init_node('visuo_fixed_aperture', anonymous=True, disable_signals=True)
    def interrupt(*_): raise KeyboardInterrupt()
    signal.signal(signal.SIGINT, interrupt); signal.signal(signal.SIGTERM, interrupt)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人IP不符')
    check_realtime_config(rospy.get_param('/panda_2/franka_control/realtime_config', 'enforce'))
    listing = rospy.ServiceProxy('/panda_2/controller_manager/list_controllers', ListControllers)
    if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
        raise RuntimeError('已有机械臂运动控制器')
    monitor = RobotMonitor(rospy, 'panda_2'); origin = monitor.wait()
    exploring = a.execute and not a.hold_check and not a.translation_check
    proof_path = None
    if exploring:
        runs = sorted(a.output.parent.parent.glob('translation_check_[0-9]*'))
        if not runs or not (runs[-1]/'control/summary.json').is_file():
            raise RuntimeError('接触探索前须先完成空载往返验证')
        proof_path = runs[-1]/'control/summary.json'
        checked_translation_proof(json.loads(proof_path.read_text()),
            json.loads(proof_path.with_name('plan.json').read_text())['origin_robot'], origin)
    if a.hold_margin and a.execute:
        monitor.arm.enable_stop_trace()
    if a.translation_check:
        checked_hold_proof(json.loads(a.hold_proof.read_text()), origin)
        translation_plan(origin)
    first = read_tactile(a.tactile)
    checked_packet(first, time.monotonic(), first['session_id']); checked_pressure_target(first, contact=True)
    if pressure_stop_reason(first, 1, contact=True) not in (None, 'bilateral_contact'):
        raise RuntimeError('本轮采集已有力限事件，不移动')
    require_unloaded(first, time.monotonic(), first['session_id'])
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output/'plan.json', dict(origin_robot=origin, execute_requested=a.execute,
        stationary_margin=a.hold_margin, handoff_check=a.handoff_check,
        fixed_width_m=origin['width_m'], gripper_commanded=False, visual_used=False,
        mode=('unloaded-translation-qualification' if a.translation_check else
              'stationary-hold-qualification' if a.hold_check else 'fixed-aperture-exploration'),
        speed_guard_mode='windowed_hold_check' if a.windowed_speed_guard else 'instantaneous',
        stopping=('measured unloaded 0.5mm translation and return, then stop' if a.translation_check else
                  'stationary 3s, wait up to 0.5s for quiet handoff, then stop' if a.handoff_check else
                  '3 second stationary hold, then stop; never continue exploration' if a.hold_check else
                  'CAD uncertainty and new measured coverage; budgets are unsuccessful stops'),
        radius_from_original_start_m=.003, max_approach_m=.002, speed_m_s=.0005,
        environment_collision_checked=False, local_clearance_confirmed=a.path_clear))
    atomic_json(a.robot_state, origin)
    if a.translation_check:
        print('空载平移检查：一次启停，沿当前末端X轴平移0.5mm，验证到位和空载后连续返回，速度0.5mm/s；原始速度5mm/s保护；触觉响应或偏离线段0.15mm即停。', flush=True)
    elif a.hold_check:
        steps = ('记录2秒静止反馈→采保持参考→原位保持3秒→停止→记录2秒反馈'
                 if a.execute else '只读记录静止反馈并核验保持参考，不启动控制器')
        print('原位保持检查：固定开口{:.3f}mm；{}；不接触、不换点、不发送夹爪指令。'.format(
            origin['width_m']*1000, steps), flush=True)
        if a.handoff_check:
            print('v10原位交接：执行时保持满3秒，最多再等0.5秒确认连续80ms稳定；保护停机不等待。', flush=True)
        if a.windowed_speed_guard:
            print('仅本次原位检查采用候选速度判据：原始TCP≥10mm/s立即锁存，10ms位移速度>5mm/s锁存；C++目标固定在启动点，位置偏移0.15mm保护保留。',flush=True)
    else:
        print('固定开口{:.3f}mm：一次启停，换位→试探→退离核验→保持并重新选点；55秒控制预算，未收敛不算成功；不发送夹爪指令。'.format(
            origin['width_m']*1000), flush=True)
    began, last_sequence, sequence_at = time.monotonic(), first['sequence'], time.monotonic()
    def packet():
        nonlocal last_sequence, sequence_at
        if rospy.is_shutdown() or time.monotonic()-began > 610:
            raise RuntimeError('固定开口实验关闭或总时间超限')
        value = read_tactile(a.tactile, expected_session=first['session_id'])
        checked_packet(value, time.monotonic(), first['session_id']); checked_pressure_target(value, contact=True)
        reason = pressure_stop_reason(value, first['sequence'], contact=True)
        if reason not in (None, 'bilateral_contact'):
            raise RuntimeError('独立力限保护：'+reason)
        if value['sequence'] < last_sequence:
            raise RuntimeError('触觉序号倒退')
        if value['sequence'] > last_sequence:
            last_sequence, sequence_at = value['sequence'], time.monotonic()
        if time.monotonic()-sequence_at > .5:
            raise RuntimeError('触觉停止更新')
        return value
    def state():
        current = monitor.snapshot()
        if (abs(current['width_m']-origin['width_m']) > .00015 or
                np.linalg.norm(transform(current['O_T_EE'])[:3, 3]-transform(origin['O_T_EE'])[:3, 3]) > .0033):
            raise RuntimeError('规划期间固定开口或全局位置越界')
        atomic_json(a.robot_state, current)
        return current
    def require_idle():
        if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
            raise RuntimeError('静态保持采样前后检测到其他运动控制器')
    def idle(label, stopped_at=None, confirmed_at=None):
        transition = None
        if stopped_at is not None:
            confirmed_at = stopped_at if confirmed_at is None else confirmed_at
            trace = monitor.arm.stop_trace(stopped_at)
            atomic_json(a.output/'stop_transition.json', dict(trace_since_monotonic_s=stopped_at,
                                                             stop_checked_monotonic_s=confirmed_at,
                                                             frames=trace))
            transition = check_stop_trace(origin, stopped_at, trace, confirmed_at=confirmed_at,
                                          diagnostic_only=a.handoff_check)
            if not transition['coverage_complete']:
                print('停机切换反馈最长间隔{:.1f}ms，无法验证间隔内的位置。继续只读记录停稳位置。'.format(
                    transition['max_feedback_gap_s']*1000), flush=True)
        with QueuedRecorder(a.output/(label+'.jsonl'), a.robot_state) as log:
            report = observe_idle(origin, state, packet, require_idle, log, rospy.is_shutdown,
                                  post_stop=transition)
        if label == 'idle_after':
            atomic_json(a.output/'idle_after_summary.json', report)
            if a.handoff_check and transition is not None:
                print('停稳后最后一帧距原点{:.3f}mm，停稳后最大漂移{:.3f}mm。'.format(
                    report['final_offset_m']*1000, report['max_settled_drift_m']*1000), flush=True)
        return report
    idle_before = None
    try:
        if a.hold_check or a.translation_check:
            idle_before = idle('idle_before')
            atomic_json(a.output/'idle_before_summary.json', idle_before)
        reference = capture_reference(state, packet, origin, rospy.is_shutdown, require_idle)
        atomic_json(a.output/'hold_reference.json', reference)
        origin['hold_reference'] = reference
        limits = ('独立原位检查：单关节差1.10Nm，静态补偿2.30N，总任务2.50N/0.5Nm。'
                  if a.hold_margin else '总任务上限2N/0.5Nm。')
        print('已采集{}帧/{:.3f}秒静止空载力矩，整轮冻结保持参考。'.format(
            reference['sample_count'], reference['span_s'])+limits, flush=True)
    except BaseException as exc:
        atomic_json(a.output/'summary.json', dict(completed=False, gripper_commanded=False,
            full_object_pose_available=False, motion_started=False, error=str(exc)))
        raise
    if not a.execute or a.hold_margin or a.translation_check or exploring:
        if a.hold_margin or a.translation_check or exploring or Path('/workspace/calibration_handoff/.tactile_hold_review_v7').is_file():
            from hold_model_review import review_preflight
            review = review_preflight(rospy, listing, reference, origin, a.output, a.hold_margin)
            if review['model']['code'] != 0:
                atomic_json(a.output/'summary.json', dict(completed=False, motion_started=False,
                    gripper_commanded=False, hold_model_review=review, error=review['message']))
                raise RuntimeError('只读预检发现保持补偿超限，未启动运动。'+review['message'])
        if not a.execute:
            print('只读预检完成，未移动；保持参考将在执行时重新采集，尚未启用补偿。', flush=True)
            return
    if a.translation_check:
        summary = dict(completed=False, translation_check_passed=False,
                       gripper_commanded=False, full_object_pose_available=False,
                       exploration_started=False)
        def check_move(destination, name):
            with QueuedRecorder(a.output/(name+'_events.jsonl'), a.robot_state) as log:
                return segment(rospy, monitor, destination, origin, packet, log, 'transfer',
                               translation_check=True)
        try:
            with QueuedRecorder(a.output/'translation_events.jsonl', a.robot_state) as log:
                summary.update(translation_qualification(origin, check_move, log))
            summary['idle_after'] = idle('idle_after')
            print('空载平移与返回检查通过，已停止；尚未开始接触探索。', flush=True)
        except BaseException as exc:
            summary.update(getattr(exc, 'translation_check_summary', dict(error=str(exc))))
            summary.update(completed=False, translation_check_passed=False)
            raise
        finally:
            summary['idle_before'] = idle_before
            summary['hold_proof'] = str(a.hold_proof)
            atomic_json(a.output/'summary.json', summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            rospy.signal_shutdown('translation qualification finished')
        return
    if a.hold_check:
        result = None
        def hold():
            nonlocal result
            try:
                with QueuedRecorder(a.output/'hold_events.jsonl', a.robot_state) as log:
                    result = segment(rospy, monitor, None, origin, packet, log, 'hold',
                                     windowed_speed_guard=a.windowed_speed_guard, stationary_margin=a.hold_margin,
                                     handoff_check=a.handoff_check)
            except BaseException as exc:
                if result is None:
                    result = getattr(exc, 'segment_result', None)
                if result is not None and not hasattr(exc, 'segment_result'):
                    result.update(completed=False, error=str(exc) or type(exc).__name__)
                    exc.segment_result = result
                raise
            return result
        summary = dict(completed=False, hold_check_passed=False, gripper_commanded=False,
                       stationary_margin=a.hold_margin, handoff_check=a.handoff_check,
                       full_object_pose_available=False, exploration_started=False)
        try:
            def after_hold():
                if a.hold_margin and result is not None and (result.get('completed') or a.handoff_check):
                    if not result.get('stop_confirmed') or 'stop_checked_monotonic_s' not in result:
                        raise RuntimeError('缺少停机确认时刻，不判断停机稳定性')
                    if a.handoff_check and not result.get('completed'):
                        # The exceptional segment path skipped its normal stationary wait.
                        # The bounded state history stays active throughout this read-only wait.
                        require_idle()
                        monitor.motion_guard = ArmMotionGuard()
                        monitor.wait()
                    confirmed = result['stop_checked_monotonic_s']
                    since = result['stop_requested_monotonic_s'] if a.handoff_check else confirmed
                    return idle('idle_after', since, confirmed)
                return idle('idle_after')
            summary.update(qualification(hold, after_hold, a.windowed_speed_guard))
            if a.hold_margin:
                if a.handoff_check:
                    evidence = result['handoff']
                    print('停机交接核验通过：末段{}帧，指令力矩最大波动{:.4f}Nm；整段原始速度超过5mm/s共{}次。'.format(
                        evidence['frames'], evidence['max_band_nm'], evidence['raw_above_motion_limit_updates']), flush=True)
                after = summary['idle_after']
                crossing = after['stop_transition']['first_outside_after_confirmation_s']
                if crossing is not None:
                    print('切换记录中首次观测到偏移超过0.15mm：相对停机确认时刻{:+.1f}ms（按ROS接收时间）。'.format(
                        crossing*1000), flush=True)
                print('3秒保持完成，已停稳。停机后距起点最大{:.3f}mm，停稳后漂移最大{:.3f}mm。'
                      '原点精度{}；不进入平移。'.format(after['max_offset_from_origin_m']*1000,
                      after['max_settled_drift_m']*1000,
                      '通过' if summary['within_origin_tolerance'] else '未通过'), flush=True)
            else:
                print('3秒原位保持检查通过，已停止；本次不会自动进入自主探索，也不代表速度峰值根因已消除。', flush=True)
        except BaseException as exc:
            summary.update(getattr(exc, 'hold_check_summary', dict(error=str(exc))))
            raise
        finally:
            summary['idle_before'] = idle_before
            atomic_json(a.output/'summary.json', summary)
            timeout_report = summary.get('hold', {}).get('handoff_timeout')
            if timeout_report:
                from hold_handoff import explain_timeout
                print(explain_timeout(timeout_report), flush=True)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            rospy.signal_shutdown('stationary hold qualification finished')
        return
    summary = dict(completed=False, gripper_commanded=False, full_object_pose_available=False,
                   continuous_controller=True, motion_started=False, translation_proof=str(proof_path))
    result = None
    try:
        with ExplorationRecorder(a.output, a.robot_state) as log:
            def idle_tick():
                require_idle()
                current = state()
                require_fixed_hand(current, origin)
                if np.linalg.norm(transform(current['O_T_EE'])[:3, 3]-
                                  transform(origin['O_T_EE'])[:3, 3]) > .00015:
                    raise RuntimeError('首次规划时起点改变')
                require_unloaded(packet(), time.monotonic(), first['session_id'])
            initial = log.plan(None, origin, origin, idle_tick)
            if initial['action'] == 'stop':
                log('decision', decision=initial)
                summary.update(reason=initial['reason'], episodes=0, final_decision=initial)
                return
            waypoint, _, _ = checked_action(initial, origin, state())

            def program(drive, tick):
                def decide(previous, robot, released):
                    if previous is None:
                        tick(None)
                        return initial
                    return log.plan(previous, robot, origin, lambda: tick(released))
                return exploration_loop(origin, lambda: monitor.snapshot(allow_guiding=True),
                                        packet, decide, drive, log)

            result = segment(rospy, monitor, waypoint[:3, 3], origin, packet, log,
                             'transfer', continuous_program=program)
            summary.update(result['exploration'], motion_started=True,
                           arm_stop_confirmed=result['stop_confirmed'], post_stop_shift_m=result['post_stop_shift_m'])
    except BaseException as exc:
        summary.update(completed=False, full_object_pose_available=False,
                       error=str(exc) or type(exc).__name__)
        if hasattr(exc, 'recording_error'):
            summary['recording_error'] = exc.recording_error
        failed = getattr(exc, 'segment_result', result)
        if failed is not None:
            summary.update(motion_started=failed.get('start_attempted', True),
                           arm_stop_confirmed=failed.get('stop_confirmed') is True,
                           failed_segment={k:v for k,v in failed.items() if k != 'samples'})
        raise
    finally:
        atomic_json(a.output/'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        rospy.signal_shutdown('fixed aperture exploration finished')


if __name__ == '__main__':
    main()
