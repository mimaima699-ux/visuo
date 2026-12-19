"""A measured, unloaded translation and return; never starts exploration."""
import argparse
import json
from pathlib import Path

import numpy as np

from trajectory import transform, rotation_distance
from fixed_aperture_policy import require_fixed_hand

DISTANCE_M = .0005
TOLERANCE_M = .00015


def checked_hold_proof(report, current=None):
    hold = report.get('hold', {})
    if report.get('translation_eligible') is False or report.get('within_origin_tolerance') is False:
        raise RuntimeError('保持记录不满足停机后原点精度或不具备平移条件')
    if report.get('stationary_margin', False) is not False or hold.get('stationary_margin', False) is not False:
        raise RuntimeError('独立补偿限值的原位检查不能用于平移')
    diagnostic = hold.get('trip_diagnostic', {})
    if (report.get('hold_check_passed') is not True or
            report.get('completed') is not True or
            report.get('arm_stop_confirmed') is not True or
            hold.get('stop_confirmed') is not True or
            hold.get('controller_trip_code') != 0 or
            hold.get('completed') is not True or hold.get('contact') is not False or
            not 3 <= hold.get('hold_duration_s', 0) < 15 or
            diagnostic.get('schema') != 'tactile-rt-trip-v3' or
            diagnostic.get('speed_guard_mode') != 'windowed_hold_check' or
            diagnostic.get('trip_code') != 0 or
            diagnostic.get('window_ready') is not True or
            diagnostic.get('tcp_speed_limit_m_s') != .01 or
            diagnostic.get('window_tcp_limit_m_s') != .005 or
            not 2.9 <= diagnostic.get('elapsed_s', 0) < 15 or
            not 0 <= diagnostic.get('peak_raw_tcp_speed_m_s', float('inf')) < .01 or
            not 0 <= diagnostic.get('peak_window_tcp_speed_m_s', float('inf')) <= .005):
        raise RuntimeError('缺少已完成并确认停止的3秒原位保持证据')
    previous = hold['stopped_robot']
    transform(previous['O_T_EE']); transform(previous['F_T_EE'])
    if current is not None:
        if previous['arm_id'] != current['arm_id'] or previous['arm_id'] != 'panda_2':
            raise RuntimeError('保持记录与当前机械臂不符')
        require_fixed_hand(current, previous)
        a, b = transform(previous['O_T_EE']), transform(current['O_T_EE'])
        if (np.linalg.norm(a[:3, 3]-b[:3, 3]) > .0003 or
                rotation_distance(a, b) > .01 or
                abs(previous['width_m']-current['width_m']) > .00015 or
                not np.allclose(previous['F_T_EE'], current['F_T_EE'], atol=1e-6, rtol=0)):
            raise RuntimeError('末端距保持点{:.3f}mm，或姿态、工具、开口已变。请在当前测试位置核验保持。'.format(
                np.linalg.norm(a[:3, 3]-b[:3, 3])*1000))
        for key in ('m_ee_kg', 'm_load_kg', 'm_total_kg', 'F_x_Ctotal_m'):
            if not np.allclose(previous['hold_state'][key], current['hold_state'][key], atol=1e-6, rtol=0):
                raise RuntimeError('保持检查之后负载配置改变；不启动平移')
    return previous


def translation_plan(origin):
    pose = transform(origin['O_T_EE'])
    # In this installation EE X is parallel to hand X and to both soft faces.
    # Assert the actual tool rotation, rather than assuming it for any tool.
    tool = transform(origin['F_T_EE'])
    c = np.sqrt(.5)
    expected = np.array([[c, c, 0], [-c, c, 0], [0, 0, 1]])
    if not np.allclose(tool[:3, :3], expected, atol=2e-5, rtol=0):
        raise RuntimeError('工具坐标朝向不符，不能确定平移检查方向')
    direction = pose[:3, 0]/np.linalg.norm(pose[:3, 0])
    return dict(distance_m=DISTANCE_M, speed_m_s=.0005, continuous_round_trip=True,
                direction_base=direction.tolist(),
                start_base_m=pose[:3, 3].tolist(),
                outward_base_m=(pose[:3, 3]+DISTANCE_M*direction).tolist(),
                endpoint_tolerance_m=TOLERANCE_M, raw_tcp_limit_m_s=.005,
                speed_guard_mode='instantaneous', gripper_commanded=False,
                exploration_started=False, full_object_pose_available=False)


def measured_endpoint(robot, origin, target, outward):
    actual = require_fixed_hand(robot, origin)[:3, 3]
    error = float(np.linalg.norm(actual-target))
    if not np.isfinite(error) or error > TOLERANCE_M:
        raise RuntimeError('平移检查实测端点误差超过0.15mm；不继续')
    pose = transform(origin['O_T_EE'])
    axis = pose[:3, 0]/np.linalg.norm(pose[:3, 0])
    advance = float(np.dot(actual-pose[:3, 3], axis))
    if outward and advance < DISTANCE_M-TOLERANCE_M:
        raise RuntimeError('实测去程不足0.35mm；不发返程指令')
    return dict(actual_base_m=actual.tolist(), error_m=error, advance_m=advance)


def checked_translation_proof(report, origin, current):
    """Recheck measured endpoints, tool and settled feedback before contact."""
    if (report.get('mode') != 'unloaded-translation-qualification' or
            report.get('completed') is not True or report.get('translation_check_passed') is not True or
            report.get('arm_stop_confirmed') is not True or report.get('gripper_commanded') is not False or
            report.get('exploration_started') is not False or report.get('error') or
            report.get('plan', {}).get('continuous_round_trip') is not True or
            len(report.get('segments', [])) != 1 or report['segments'][0].get('name') != 'round_trip'):
        raise RuntimeError('尚无已通过并确认停机的连续空载往返记录')
    segment = report['segments'][0]['result']
    after = report.get('idle_after', {})
    if (segment.get('completed') is not True or segment.get('stop_confirmed') is not True or
            segment.get('contact') is not False or segment.get('controller_trip_code') != 0 or
            segment.get('stationary_margin') is not False or segment.get('speed_guard_mode') != 'instantaneous' or
            not 0 <= after.get('max_position_drift_m', np.inf) <= TOLERANCE_M or
            not after.get('unique_robot_frames', 0) >= 20 or not after.get('source_span_s', 0.) >= 1.5):
        raise RuntimeError('空载往返缺少合格的运动或停稳证据')
    plan = translation_plan(origin)
    for name in ('outward_robot', 'final_robot', 'settled_robot'):
        outward = name == 'outward_robot'
        target = plan['outward_base_m' if outward else 'start_base_m']
        measured_endpoint(segment[name], origin, target, outward)
    if origin['arm_id'] != 'panda_2' or current['arm_id'] != origin['arm_id']:
        raise RuntimeError('往返记录不属于当前机器人')
    measured_endpoint(current, origin, plan['start_base_m'], False)
    for key in ('m_ee_kg','m_load_kg','m_total_kg','F_x_Ctotal_m'):
        if not np.allclose(current['hold_state'][key], origin['hold_state'][key], atol=1e-6, rtol=0):
            raise RuntimeError('空载往返后负载配置已改变')


def qualification(origin, move, record):
    """A failure stops the sequence; never guess an automatic recovery path."""
    plan = translation_plan(origin)
    start = np.array(plan['start_base_m'])
    summary = dict(completed=False, translation_check_passed=False,
                   mode='unloaded-translation-qualification', plan=plan,
                   gripper_commanded=False, exploration_started=False,
                   full_object_pose_available=False, segments=[])
    try:
        summary['arm_stop_confirmed'] = False
        end = np.array(plan['outward_base_m'])
        result = move(end, 'round_trip')
        clean = {k:v for k,v in result.items() if k != 'samples'}
        summary['segments'].append(dict(name='round_trip', result=clean))
        summary['arm_stop_confirmed'] = result.get('stop_confirmed') is True
        if (not result.get('completed') or not summary['arm_stop_confirmed'] or
                result.get('controller_trip_code') != 0 or result.get('contact') is not False or
                result.get('speed_guard_mode') != 'instantaneous' or result.get('stationary_margin') or
                not all(result.get(k) for k in ('outward_robot','final_robot','settled_robot'))):
            raise RuntimeError('往返未完成、缺少实测反馈、受力或停止未确认')
        for name, robot, target in [('outward',result['outward_robot'],end),
                                    ('return',result['final_robot'],start),
                                    ('after_stop',result['settled_robot'],start)]:
            measured = measured_endpoint(robot, origin, target, name == 'outward')
            record('measured_endpoint', name=name, **measured)
            if name == 'outward':
                summary['measured_outward_m'] = measured['advance_m']
            elif name == 'return':
                summary['active_return_error_m'] = measured['error_m']
            else:
                summary['measured_return_error_m'] = measured['error_m']
        summary.update(completed=True, translation_check_passed=True)
        return summary
    except BaseException as exc:
        failed = getattr(exc, 'segment_result', None)
        if failed is not None:
            summary['failed_segment'] = {k:v for k,v in failed.items() if k != 'samples'}
            summary['arm_stop_confirmed'] = failed.get('stop_confirmed') is True
        summary['error'] = str(exc) or type(exc).__name__
        exc.translation_check_summary = summary
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    proofs = parser.add_mutually_exclusive_group(required=True)
    proofs.add_argument('--hold-proof', type=Path)
    proofs.add_argument('--translation-proof', type=Path)
    args = parser.parse_args()
    if args.hold_proof:
        checked_hold_proof(json.loads(args.hold_proof.read_text()))
        print('已有3秒保持及停止证据通过；本检查未连接硬件。')
    else:
        origin = json.loads(args.translation_proof.with_name('plan.json').read_text())['origin_robot']
        checked_translation_proof(json.loads(args.translation_proof.read_text()), origin, origin)
        print('空载往返记录通过离线复核；仍须核对当前机器人、开口和负载。')
