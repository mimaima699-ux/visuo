"""Stationary diagnostics only; no contact planner or gripper commands."""
import time

import numpy as np

from fixed_aperture_policy import require_fixed_hand
from tactile_scan_policy import require_unloaded
from trajectory import transform

ORIGIN_TOLERANCE_M = .00015
POST_STOP_ENVELOPE_M = .00050
POST_STOP_DRIFT_M = .00005


def check_stop_trace(origin, stopped_at, trace, *, confirmed_at=None, diagnostic_only=False):
    """Bound the switch transient too; never apply the settled reference to motion."""
    anchor = transform(origin['O_T_EE'])[:3, 3]
    peak, last = 0., stopped_at
    confirmed_at = stopped_at if confirmed_at is None else confirmed_at
    first_outside, peak_at = None, stopped_at
    max_gap = 0.
    for state in trace:
        stamp = state['received']
        if not 0 <= stamp-last < float('inf') or state['robot_mode'] not in (1, 2):
            raise RuntimeError('停机切换阶段反馈倒退或模式异常')
        max_gap = max(max_gap, stamp-last)
        if max_gap > .15 and not diagnostic_only:
            raise RuntimeError('停机切换阶段反馈间断超过150ms')
        if state['current_errors'] or any(state['joint_collision']) or any(state['cartesian_collision']):
            raise RuntimeError('停机切换阶段出现机器人错误或碰撞')
        offset = float(np.linalg.norm(transform(state['O_T_EE'])[:3, 3]-anchor))
        if offset > peak:
            peak, peak_at = offset, stamp
        if first_outside is None and offset > ORIGIN_TOLERANCE_M:
            first_outside = stamp
        last = stamp
    if not trace or trace[-1]['robot_mode'] != 1 or not stopped_at <= confirmed_at <= last:
        raise RuntimeError('停止后未取得空闲模式反馈')
    if peak > POST_STOP_ENVELOPE_M:
        raise RuntimeError('停机切换时距原点 {:.3f} mm，超过0.50mm诊断范围'.format(peak*1000))
    return dict(frames=len(trace), last_stamp_s=last, max_offset_m=peak,
                coverage_complete=max_gap <= .15, max_feedback_gap_s=max_gap,
                peak_after_confirmation_s=peak_at-confirmed_at,
                first_outside_after_confirmation_s=None if first_outside is None else first_outside-confirmed_at,
                stop_confirmation_delay_s=confirmed_at-stopped_at)


def observe_idle(origin, read_state, read_packet, require_idle, record, shutdown,
                 clock=time.monotonic, pause=time.sleep, *, post_stop=None):
    """Two seconds of unique ROS states, explicitly not a 1kHz recording."""
    require_idle()
    began, last_stamp, session = clock(), None, None
    count, max_drift, max_dq = 0, 0., 0.
    first_stamp = None
    anchor = transform(origin['O_T_EE'])[:3, 3]
    settled, max_local = None, 0.
    if post_stop is not None:
        max_drift = post_stop['max_offset_m']
    while clock()-began < 2.:
        if shutdown():
            raise RuntimeError('静止记录被ROS关闭中断')
        state, packet = read_state(), read_packet()
        session = packet['session_id'] if session is None else session
        require_unloaded(packet, clock(), session)
        pose = require_fixed_hand(state, origin)
        drift = float(np.linalg.norm(pose[:3, 3]-anchor))
        stamp = state['arm_received_monotonic_s']
        if not 0 <= clock()-stamp <= .25 or (last_stamp is not None and stamp < last_stamp):
            raise RuntimeError('静止记录的机器人来源时刻过期或倒退')
        if stamp != last_stamp:
            record('idle_sample', robot=state, tactile=packet, offset_from_origin_m=drift)
            if post_stop is None:
                if drift > ORIGIN_TOLERANCE_M:
                    raise RuntimeError('静止检查距原点 {:.3f} mm，超过0.15mm'.format(drift*1000))
            else:
                previous = post_stop['last_stamp_s'] if last_stamp is None else last_stamp
                if not 0 <= stamp-previous <= .15 or state.get('robot_mode') != 1:
                    raise RuntimeError('停机观察反馈间断或机器人未处于空闲模式')
                if drift > POST_STOP_ENVELOPE_M:
                    raise RuntimeError('停机后距原点 {:.3f} mm，超过0.50mm诊断范围'.format(drift*1000))
                if settled is None:
                    settled = pose[:3, 3].copy()
                max_local = max(max_local, float(np.linalg.norm(pose[:3, 3]-settled)))
                if max_local > POST_STOP_DRIFT_M:
                    raise RuntimeError('停稳后仍漂移 {:.3f} mm，超过0.05mm'.format(max_local*1000))
            first_stamp = stamp if first_stamp is None else first_stamp
            count += 1
            max_drift = max(max_drift, drift)
            max_dq = max(max_dq, float(np.max(np.abs(state['dq_rad_s']))))
            last_stamp = stamp
        pause(.02)
    require_idle()
    span = 0. if count < 2 else last_stamp-first_stamp
    if count < 20 or span < 1.5:
        raise RuntimeError('静止记录不足20个唯一机器人帧/1.5秒；不启用或判定保持通过')
    report = dict(unique_robot_frames=count, source_span_s=span,
                  observed_rate_hz=(count-1)/span, max_position_drift_m=max_drift,
                  max_abs_joint_speed_rad_s=max_dq, sampling='ROS feedback, not 1kHz')
    if post_stop is not None:
        report.update(stop_transition=post_stop, max_settled_drift_m=max_local,
                      final_offset_m=drift, max_offset_from_origin_m=max_drift,
                      within_origin_tolerance=(post_stop.get('coverage_complete', True) and
                                               max_drift <= ORIGIN_TOLERANCE_M))
    return report


def qualification(hold, idle_after, windowed_speed_guard=False):
    """A hold pass never enters exploration, even when all checks pass."""
    summary = dict(mode='stationary-hold-qualification', completed=False,
                   hold_check_passed=False, gripper_commanded=False,
                   full_object_pose_available=False, exploration_started=False,
                   raw_rt_tcp_limit_m_s=.01 if windowed_speed_guard else .005, raw_rt_joint_limit_rad_s=.08,
                   speed_guard_mode='windowed_hold_check' if windowed_speed_guard else 'instantaneous',
                   passive_and_rt_sampling_equal=False)
    after_attempted = False
    try:
        result = hold()
        summary['hold'] = {k:v for k,v in result.items() if k != 'samples'}
        summary['arm_stop_confirmed'] = result.get('stop_confirmed') is True
        if not result.get('stop_confirmed') or not result.get('completed'):
            raise RuntimeError('原位保持未完成或停止未确认')
        if result.get('controller_trip_code') != 0:
            raise RuntimeError('原位保持的最终实时保护未确认正常')
        handoff = result.get('handoff_check', False)
        if handoff:
            summary.update(translation_eligible=False, handoff_check=True)
            if not windowed_speed_guard or not result.get('stationary_margin'):
                raise RuntimeError('停机交接检查模式不匹配')
        if windowed_speed_guard:
            diagnostic=result.get('trip_diagnostic',{})
            versions = ('tactile-rt-trip-v4', 'tactile-rt-trip-v5') if handoff else ('tactile-rt-trip-v3',)
            if (diagnostic.get('schema') not in versions or
                    diagnostic.get('speed_guard_mode') != 'windowed_hold_check' or
                    diagnostic.get('trip_code') != 0 or diagnostic.get('window_ready') is not True or
                    diagnostic.get('elapsed_s',0.) < 2.9 or
                    diagnostic.get('tcp_speed_limit_m_s') != .01 or
                    diagnostic.get('window_tcp_limit_m_s') != .005 or
                    not .01-1e-10 <= diagnostic.get('window_span_s',0.) <= .020000001 or
                    not 0 <= diagnostic.get('peak_raw_tcp_speed_m_s',float('inf')) < .01 or
                    not 0 <= diagnostic.get('peak_window_tcp_speed_m_s',float('inf')) <= .005):
                raise RuntimeError('缺少通过3秒原位窗口速度检查的实时证据')
            summary.update(window_tcp_limit_m_s=.005,window_duration_s=.01)
        if result.get('hold_duration_s', 0.) < 3.:
            raise RuntimeError('原位保持不足3秒，不判定通过')
        summary['active_hold_passed'] = True
        after_attempted = True
        summary['idle_after'] = idle_after()
        if handoff:
            if (not result.get('rt_trace_received') or not result.get('handoff', {}).get('verified')
                    or diagnostic.get('handoff_ready') is not True):
                raise RuntimeError('停机交接未验证：'+result.get('rt_trace_error', '缺少最终实时记录'))
            summary['handoff_verified'] = True
        if result.get('stationary_margin'):
            after = summary['idle_after']
            if not after.get('stop_transition', {}).get('coverage_complete', True):
                summary.update(reason='stop_feedback_gap', within_origin_tolerance=False,
                               translation_eligible=False)
                raise RuntimeError('停机切换反馈间隔{:.1f}ms超过150ms；已保留停稳记录，不能确认切换精度'.format(
                    after['stop_transition']['max_feedback_gap_s']*1000))
            if 'within_origin_tolerance' not in after:
                raise RuntimeError('缺少停机后位置与稳定性证据')
            summary.update(post_stop_stable=True, within_origin_tolerance=after['within_origin_tolerance'],
                           translation_eligible=False)
            # Completion of an isolated diagnostic is not a return-accuracy pass.
            if not after['within_origin_tolerance']:
                summary.update(completed=True, reason='stable_but_offset_after_stop')
                return summary
        summary.update(completed=True, hold_check_passed=True, arm_stop_confirmed=True)
        return summary
    except BaseException as exc:
        failed = getattr(exc, 'segment_result', summary.get('hold'))
        if failed is not None:
            summary.update(hold={k:v for k,v in failed.items() if k != 'samples'},
                           arm_stop_confirmed=failed.get('stop_confirmed') is True)
        summary['error'] = str(exc) or type(exc).__name__
        # Read-only evidence after a fault is allowed only after confirmed stop.
        if summary.get('arm_stop_confirmed') and not after_attempted:
            try:
                summary['idle_after'] = idle_after()
            except BaseException as after_error:
                summary['idle_after_error'] = str(after_error) or type(after_error).__name__
        if hasattr(exc, 'recording_error'):
            summary['recording_error'] = exc.recording_error
        exc.hold_check_summary = summary
        raise
