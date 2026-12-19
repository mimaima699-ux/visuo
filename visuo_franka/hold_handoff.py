"""Evidence for a normal, stationary controller handoff. Never authorizes travel."""
import math

import numpy as np


def ready(d):
    return (d.get('schema') in ('tactile-rt-trip-v4', 'tactile-rt-trip-v5') and d.get('handoff_ready') is True
            and d.get('trip_code') == 0 and d.get('numeric_fault_code') == 0
            and d.get('speed_fault_mask') == 0 and d.get('finite_mask') == 255
            and d.get('robot_mode') == 2 and d.get('window_ready') is True
            and d.get('handoff_quiet_s', 0.) >= .08 and 0 <= d.get('handoff_band_nm', 1.) <= .08
            and 0 < d['period_s'] <= .002 and 0 <= d['tcp_speed_m_s'] <= .005
            and 0 <= d['max_joint_speed_rad_s'] <= .01
            and 0 <= d['window_tcp_speed_m_s'] <= .0005)


def exit_request(observation, now, active_since):
    """Reject stale, delayed, or previous-session telemetry, including queued ROS data."""
    if not observation:
        return None
    d, received = observation
    try:
        if not ready(d):
            return None
        start = d['controller_start_monotonic_s']
        sample = start + d['elapsed_s']
        if (active_since <= start and 3. <= d['elapsed_s'] < 3.75 and
                sample <= received <= now and now - sample <= .030):
            return d
    except (KeyError, TypeError, ValueError):
        return None
    return None


def wait_report(observation, now, active_since, first=None):
    if not observation:
        return dict(reason='无实时诊断')
    d, received = observation
    reason = ('未收到同一轮的新鲜稳定帧' if d.get('handoff_ready') else '实时判据未就绪')
    report = dict(reason=reason, received_age_s=now-received, diagnostic=d,
                  requested_after_s=now-active_since)
    if first and 'handoff_rejections' in first and 'handoff_rejections' in d and (
            first['controller_start_monotonic_s'] == d['controller_start_monotonic_s'] and
            first['update_count'] < d['update_count']):
        delta = {k:v-first['handoff_rejections'][k] for k,v in d['handoff_rejections'].items()}
        if min(delta.values()) >= 0:
            report.update(wait_rejections=delta, observed_updates=d['update_count']-first['update_count'])
    return report


def explain_timeout(report):
    counts = report.get('wait_rejections')
    if counts is None:
        return report['reason']+'，等待阶段统计不足'
    names = dict(period='周期', position='位置', joint_speed='关节速度', raw_speed='瞬时速度',
                 window_warmup='窗口未就绪', window_speed='窗口速度', torque_gap='单周期指令力矩差',
                 torque_band='80ms力矩波动')
    failures = ['{}{}次'.format(names[k],v) for k,v in counts.items() if v]
    return '等待阶段{}次更新：{}'.format(report['observed_updates'],
            '、'.join(failures) if failures else '未见判据超差，需核对诊断到达时间与会话')


def verify_exit(trace, request, final):
    """Recheck the actual terminal interval, including cycles after the stop request."""
    if (not request or request.get('schema') != final.get('schema') or not ready(request) or not ready(final) or trace['trip_code'] != 0 or
            not trace['controller_start_monotonic_s'] == request['controller_start_monotonic_s']
            == final['controller_start_monotonic_s'] or
            not 0 <= final['elapsed_s'] - request['elapsed_s'] <= .100 or
            not request['update_count'] <= final['update_count'] == trace['samples'][-1][0] or
            final['raw_above_motion_limit_updates'] != request['raw_above_motion_limit_updates'] or
            final.get('handoff_rejections') != request.get('handoff_rejections')):
        raise ValueError('停机末帧与稳定交接请求不一致')
    rows = np.asarray(trace['samples'], dtype=float)
    index = trace['columns'].index
    dt = rows[:, index('period_s')]
    # Reconstruct duration from robot periods, not the ROS receive interval.
    spans = np.r_[0., np.cumsum(dt[:0:-1])]
    n = int(np.searchsorted(spans, .080 - 1e-12)) + 1
    tail = rows[-n:]
    def col(name):
        return tail[:, index(name)]
    if (n < 41 or n > len(rows) or not np.isfinite(tail).all() or
            not np.all(np.diff(col('update_count')) == 1) or
            not np.all(np.diff(col('elapsed_s')) > 0) or
            not math.isclose(col('elapsed_s')[-1], final['elapsed_s'], abs_tol=1e-9) or
            np.any(col('period_s') <= 0) or np.any(col('period_s') > .002) or
            np.any(col('trip_code')) or np.any(col('numeric_fault_code')) or
            np.any(col('finite_mask') != 255) or np.any(col('torque_calculated') != 1) or
            np.any(col('target_valid') != 1) or np.max(np.abs(col('anchor_displacement_m'))) > .00008 or
            np.max(np.abs(col('tcp_speed_m_s'))) > .005 or
            np.max(np.abs(col('max_joint_speed_rad_s'))) > .01):
        raise ValueError('停机前连续80ms的位置、速度或反馈不合格')
    def torques(prefix):
        i = index(prefix + '_torque1_nm')
        return tail[:, i:i+7]
    previous, sent = torques('previous'), torques('commanded')
    gap = float(np.max(np.abs(previous - sent)))
    band = float(np.max(np.ptp(np.vstack((previous, sent)), axis=0)))
    if gap > .05 or band > .08:
        raise ValueError('停机前力矩指令仍在变化')
    return dict(verified=True, frames=n, span_s=float(spans[n-1]), max_gap_nm=gap,
                max_band_nm=band, last_command_nm=sent[-1].tolist(),
                last_previous_nm=previous[-1].tolist(),
                updates_after_observation=final['update_count'] - request['update_count'],
                raw_above_motion_limit_updates=final['raw_above_motion_limit_updates'])
