#!/usr/bin/env python3
"""Analyze recorded raw robot states offline; never contacts ROS or the robot."""
import argparse
import json
from pathlib import Path

import numpy as np

from passive_speed import timing_report
from plan import load_kinematics
from tactile_core import atomic_json


def review(rows, kin):
    timing = timing_report(rows)
    velocities, positions, errors = [], [], []
    for row in rows:
        pose, jacobian = kin._fk_jacobian(row['q_rad'])
        observed = np.asarray(row['O_T_EE']).reshape((4,4), order='F')
        errors.append(float(np.linalg.norm(pose[:3,3]-observed[:3,3])))
        positions.append(observed[:3,3])
        velocities.append((jacobian@np.asarray(row['dq_rad_s']))[:3])
    if not np.isfinite(velocities).all() or max(errors) > 1e-5:
        raise RuntimeError('机器人反馈与离线运动学不匹配，不能比较速度')
    positions = np.asarray(positions)
    speed = np.linalg.norm(velocities, axis=1)
    stamps = np.asarray([r['robot_time_s'] for r in rows])
    derivative_speed = np.linalg.norm(np.diff(positions,axis=0),axis=1)/np.diff(stamps)
    peak = int(np.argmax(speed))
    return dict(**timing, schema='passive-speed-review-v1',
        motion_controller_started=False, raw_tcp_limit_m_s=.005,
        raw_samples_above_5mm_s=int(np.sum(speed > .005)), max_raw_tcp_speed_m_s=float(speed[peak]),
        peak_robot_time_s=rows[peak]['robot_time_s'], max_fk_position_error_m=max(errors),
        raw_speed_percentiles_m_s={str(p):float(np.percentile(speed,p)) for p in [50,90,99,100]},
        max_displacement_from_first_m=float(np.linalg.norm(positions-positions[0],axis=1).max()),
        max_source_position_difference_speed_m_s=float(derivative_speed.max()),
        finite_difference_is_diagnostic_only=True, sensor_noise_only_proven=False,
        speed_peak_physical_cause_resolved=False, protection_thresholds_changed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    rows=[json.loads(line) for line in (args.directory/'raw_states.jsonl').open()]
    summary=json.loads((args.directory/'summary.json').read_text())
    if not summary.get('completed') or not summary.get('state_publisher_restored'):
        raise RuntimeError('记录未完成或原状态发布器未恢复，先检查summary.json')
    report=review(rows,load_kinematics(Path(__file__).resolve().parents[1]))
    atomic_json(args.directory/'speed_review.json',report)
    print('只读记录{}帧，实际{:.1f}Hz，来源最大间隔{:.3f}ms；原始TCP速度最大{:.3f}mm/s，超过5mm/s共{}帧。'.format(
        report['unique_source_frames'],report['observed_rate_hz'],report['max_source_gap_s']*1000,
        report['max_raw_tcp_speed_m_s']*1000,report['raw_samples_above_5mm_s']))
    print('已恢复原状态发布器；本次未发送运动。丢帧和采样间隔见speed_review.json，不自动判为噪声。')


if __name__ == '__main__':
    main()
