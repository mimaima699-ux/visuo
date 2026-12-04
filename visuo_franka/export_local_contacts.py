#!/usr/bin/env python3
"""Export separate sensor-frame contact patches; never infer a robot-frame pose."""
import argparse
import json
from pathlib import Path

import numpy as np

from tactile_core import atomic_json, force_arrays


def export(session):
    root = Path(__file__).resolve().parents[1]
    geometry = json.loads((root / 'calibration_handoff_20261017/results/'
                           'paxini_vendor_review_20261201/gripper_geometry_draft.json').read_text())
    collected = {k: {} for k in ('13', '17')}
    moving_finger_frames = 0
    samples = synchronized = 0
    rejected = {}
    for line in (session / 'tactile/samples.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get('type') != 'sample':
            continue
        samples += 1
        try:
            for k in collected:
                force_arrays(row['modules'][k])
            robot = row.get('robot')
            if robot is None:
                raise ValueError('missing_fresh_robot_state')
            start, finish = row['sample_started_monotonic_s'], row['sample_finished_monotonic_s']
            if not 0 <= finish-start <= .3:
                raise ValueError('tactile_sample_too_long')
            middle = (start+finish)/2
            if any(abs(robot[k]-middle) > .15 for k in ('arm_received_monotonic_s', 'gripper_received_monotonic_s')):
                raise ValueError('robot_tactile_skew')
            dq = np.asarray(robot['dq_rad_s'])
            if dq.shape != (7,) or not np.isfinite(dq).all() or np.max(abs(dq)) > .01:
                raise ValueError('arm_not_static')
            fingers = np.asarray(robot['finger_positions_m'])
            if fingers.shape != (2,) or not np.isfinite(fingers).all() or np.any(fingers < 0) or np.any(fingers > .041):
                raise ValueError('invalid_finger_state')
        except (ValueError, KeyError, TypeError) as exc:
            reason = str(exc)
            rejected[reason] = rejected.get(reason, 0)+1
            continue
        synchronized += 1
        moving_finger_frames += int(row.get('patch_safety_limits', {}).get('schema') == 'close-patch-safety-v2')
        for k in collected:
            detection = row['detection'][k]
            if not detection['contact']:
                continue
            for index in detection['active_taxel_indices']:
                if type(index) is not int or not 0 <= index < 135:
                    raise ValueError('invalid_taxel_index')
                force = detection['positive_normal_delta_n'][index]
                if (row.get('patch_safety_limits', {}).get('schema') == 'close-patch-safety-v2' and
                        force < max(.2, detection['on_threshold_n'])-1e-8):
                    continue
                previous = collected[k].get(index)
                if previous is None or force > previous['normal_delta_n']:
                    collected[k][index] = dict(taxel_index=index,
                        point_sensor_m=geometry['modules'][k]['taxel_positions_m'][index],
                        normal_delta_n=force, sequence=row['sequence'], robot=robot)
    report = dict(schema='visuo-local-contact-patches-v1', samples=samples,
                  synchronized_static_frames=synchronized, rejected_frames=rejected,
                  point_cloud_kind='separate_sensor_frame_contact_taxel_centres',
                  taxel_order_verified=False, geometry_calibrated=False,
                  full_object_pose_available=False, executable=False,
                  finger_motion_allowed=True,
                  finger_positions_are_sample_time_approximation=True,
                  patch_v2_frames=moving_finger_frames,
                  modules={k: list(v.values()) for k, v in collected.items()})
    report['status'] = 'local_contact_patches_need_mount_calibration' if any(collected.values()) else 'no_synchronized_contact_points'
    atomic_json(session/'local_contacts.json', report)
    for k, points in collected.items():
        if not points:
            continue
        lines = ['ply', 'format ascii 1.0', 'comment separate sensor frame; mounting and index order unverified',
                 'element vertex {}'.format(len(points)), 'property float x', 'property float y', 'property float z', 'end_header']
        lines += [' '.join(str(v) for v in p['point_sensor_m']) for p in points.values()]
        (session/('module_'+k+'_sensor_frame.ply')).write_text('\n'.join(lines)+'\n')
    print('采样 {} 帧，同步静止有效 {} 帧；局部接触点：{}。'.format(
        samples, synchronized, {k: len(v) for k, v in collected.items()}))
    print('结果：{}；两模块采用各自坐标系，尚未合并或估计实机位姿。'.format(session/'local_contacts.json'))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    export(parser.parse_args().session)
