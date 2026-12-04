#!/usr/bin/env python3
"""Offline, explicitly assumed mounting model and replay. Never controls hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def rigid(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError('Invalid transform')
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid homogeneous row')
    if not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=5e-5):
        raise ValueError('Non-rigid rotation')
    if abs(np.linalg.det(value[:3, :3])-1) > 5e-5:
        raise ValueError('Improper rotation')
    return value


def base_from_hand(robot):
    flange_from_hand = np.eye(4)
    a = -np.pi/4
    flange_from_hand[:3, :3] = [[np.cos(a), -np.sin(a), 0],
                               [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    return rigid(robot['O_T_EE']) @ np.linalg.inv(rigid(robot['F_T_EE'])) @ flange_from_hand


def sensor_transform(points, side, offset, body_z=.0584, extension=.063,
                     centre_shift=0., y_reversed=False):
    """Candidate sensor->old Panda finger, whose origin is hand z=58.4mm.

    Taxel extrema anchor the assumed square edge; they are NOT casing extrema.
    Local +Z is assumed inward, and local +Y is assumed toward the gripper body.
    """
    points = np.asarray(points, dtype=float)
    if points.shape != (135, 3) or not np.isfinite(points).all() or np.max(abs(points)) > .15:
        raise ValueError('Expected 135 finite taxels in metres')
    if side not in (-1, 1) or not np.isfinite([offset, body_z, extension, centre_shift]).all():
        raise ValueError('Invalid mounting parameters')
    ysign = 1 if y_reversed else -1
    xsign = side * ysign
    rotation = np.array([[xsign, 0, 0], [0, 0, -side], [0, ysign, 0]], dtype=float)
    xcentre = (points[:, 0].min()+points[:, 0].max())/2
    yedge = points[:, 1].max() if y_reversed else points[:, 1].min()
    zsurface = float(np.median(points[:, 2]))
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = [-xsign*xcentre, centre_shift-side*offset+side*zsurface,
                     body_z+extension-.0584-ysign*yedge]
    return rigid(result)


def place(points, side, finger_position, mounting, hand):
    finger = np.eye(4)
    finger[:3, 3] = [0, side*finger_position, .0584]
    transform = rigid(hand) @ finger @ rigid(mounting)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points @ transform[:3, :3].T + transform[:3, 3]


def replay(samples, model):
    records, rejected, seen = [], {}, set()
    for row in samples:
        if row.get('type') != 'sample':
            continue
        try:
            identifier = (row['session_id'], row['sequence'])
            if identifier in seen:
                continue
            seen.add(identifier)
            robot = row['robot']
            start, finish = row['sample_started_monotonic_s'], row['sample_finished_monotonic_s']
            if not np.isfinite([start, finish]).all() or not 0 <= finish-start <= .3:
                raise ValueError('sampling_duration')
            mid = (start+finish)/2
            if any(not np.isfinite(robot[k]) or abs(robot[k]-mid) > .15
                   for k in ('arm_received_monotonic_s', 'gripper_received_monotonic_s')):
                raise ValueError('robot_skew')
            dq = np.asarray(robot['dq_rad_s'])
            if dq.shape != (7,) or not np.isfinite(dq).all() or np.max(abs(dq)) > .01:
                raise ValueError('arm_motion')
            fingers = np.asarray(robot['finger_positions_m'])
            if fingers.shape != (2,) or not np.isfinite(fingers).all() or np.any(fingers < 0) or np.any(fingers > .041):
                raise ValueError('finger_state')
            hand = base_from_hand(robot)
            pending = []
            for key, module in model['modules'].items():
                detection = row['detection'][key]
                if not detection['contact']:
                    continue
                indices = detection['active_taxel_indices']
                if (any(type(i) is not int or not 0 <= i < 135 for i in indices)
                        or len(set(indices)) != len(indices)):
                    raise ValueError('taxel_index')
                forces = np.asarray(detection['positive_normal_delta_n'])
                threshold = max(.2, float(detection['on_threshold_n']))
                if forces.shape != (135,) or not np.isfinite(forces).all() or not np.isfinite(threshold):
                    raise ValueError('force_data')
                for index in indices:
                    if forces[index] < threshold-1e-8:
                        continue
                    local = module['taxel_positions_m'][index]
                    position = float(fingers[module['finger_index']])
                    point = place([local], module['side'], position,
                                  module['finger_from_sensor_candidate'], hand)[0]
                    pending.append(dict(module=key, taxel_index=index, vendor_id_candidate=index+1,
                                        sequence=row['sequence'], session_id=row['session_id'],
                                        normal_delta_n=float(forces[index]), finger_position_m=position,
                                        width_m=float(fingers.sum()), point_sensor_m=local,
                                        point_base_m_candidate=point.tolist()))
            records.extend(pending)
        except (KeyError, TypeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else 'missing_or_invalid_state'
            rejected[reason] = rejected.get(reason, 0)+1
    strongest = {}
    for record in records:
        key = (record['module'], record['taxel_index'])
        if key not in strongest or record['normal_delta_n'] > strongest[key]['normal_delta_n']:
            strongest[key] = record
    return records, list(strongest.values()), rejected


def write_ply(path, records):
    lines = ['ply', 'format ascii 1.0',
             'comment UNCALIBRATED mounting candidate; not a complete object cloud; metres',
             'element vertex '+str(len(records)), 'property float x', 'property float y',
             'property float z', 'property uchar red', 'property uchar green',
             'property uchar blue', 'end_header']
    for record in records:
        rgb = '29 112 200' if record['module'] == '13' else '222 112 29'
        lines.append(' '.join('{:.9f}'.format(v) for v in record['point_base_m_candidate'])+' '+rgb)
    path.write_text('\n'.join(lines)+'\n')


def write_urdf(path, model):
    """Standalone candidate convention, deliberately without hardware interfaces."""
    robot = ET.Element('robot', name='panda_tactile_mount_UNCALIBRATED')
    robot.append(ET.Comment('Offline candidate only. No hardware interface. Mount dimensions are assumptions.'))
    for name in ('flange', 'hand', 'finger13', 'finger17', 'sensor13', 'sensor17'):
        ET.SubElement(robot, 'link', name=name)
    joint = ET.SubElement(robot, 'joint', name='flange_hand', type='fixed')
    ET.SubElement(joint, 'parent', link='flange')
    ET.SubElement(joint, 'child', link='hand')
    ET.SubElement(joint, 'origin', xyz='0 0 0', rpy='0 0 -0.7853981633974483')
    for key, module in model['modules'].items():
        joint = ET.SubElement(robot, 'joint', name='finger_joint'+key, type='prismatic')
        ET.SubElement(joint, 'parent', link='hand')
        ET.SubElement(joint, 'child', link='finger'+key)
        ET.SubElement(joint, 'origin', xyz='0 0 0.0584', rpy='0 0 0')
        ET.SubElement(joint, 'axis', xyz='0 {} 0'.format(module['side']))
        ET.SubElement(joint, 'limit', lower='0', upper='0.04', effort='0', velocity='0')
        matrix = np.asarray(module['finger_from_sensor_candidate'])
        rpy = '-1.5707963267948966 0 3.141592653589793' if module['side'] == 1 else '-1.5707963267948966 0 0'
        joint = ET.SubElement(robot, 'joint', name='sensor_mount'+key, type='fixed')
        ET.SubElement(joint, 'parent', link='finger'+key)
        ET.SubElement(joint, 'child', link='sensor'+key)
        ET.SubElement(joint, 'origin', xyz=' '.join(str(v) for v in matrix[:3, 3]), rpy=rpy)
    ET.indent(robot)
    path.write_text(ET.tostring(robot, encoding='unicode')+'\n')


def build(root, session, output, body_z=.0584):
    if output.exists():
        raise ValueError('Output already exists; refusing overwrite')
    mounts = root/'calibration_handoff_20261017/results/hardware_mount_20261203'
    source = root/'calibration_handoff_20261017/results/paxini_vendor_review_20261201/PX6AX-GEN4-GR-M2824-Gripper_candidate.json'
    vendor = json.loads(source.read_text())
    points = np.asarray(vendor['taxel_positions_source_units'], dtype=float)*.001
    consistency = json.loads((mounts/'paired_gap_consistency.json').read_text())
    offset = consistency['descriptive_mean_offset_mm']*.001
    model = dict(schema='paxini-offline-mount-candidate-v1', calibrated=False, executable=False,
                 full_object_pose_available=False, intended_use='offline_assumption_review_only',
                 sensor_model=vendor['model'], vendor_source=str(source),
                 vendor_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 kinematic_convention='old Panda hand; flange Rz(-45deg); finger origins hand z=58.4mm; same finger rotations',
                 parameters=dict(combined_offset_m=offset, body_bottom_hand_z_m_assumed=body_z,
                                 body_to_bottom_m=.063, closing_centre_shift_m_assumed=0.,
                                 sensor_x_center_hand_x_m_assumed=0.),
                 assumptions=[
                     '模块13→hand+Y、17→hand−Y，仅照片与历史运动学候选',
                     '两侧闭合方向偏移等分，触面闭合中面与hand中面重合',
                     '两金属夹指横向中心也在hand X=0；用户居中仅确认传感器相对金属指',
                     '白色机身底面hand Z=58.4mm为预览占位，不能由关节原点证明',
                     '以最低Y测点代替方正外壳底边；测点边缘到外壳边缘距离未知',
                     '厂家+Y朝向机身、+Z朝向间隙；两侧使用右手旋转，不使用镜像变换',
                     '当前高速板串口索引i对应厂家Excel编号i+1，仍待核验',
                     '不建模软胶压缩和传感器倾斜；力值不转换成几何深度'],
                 uncertainty=dict(statistically_calibrated=False, translation_sigma_m=None,
                                  note='下述参数滑块仅敏感性示例，不是置信区间'),
                 modules={})
    for key, side, finger_index in [('13', 1, 0), ('17', -1, 1)]:
        model['modules'][key] = dict(side=side, finger_index=finger_index,
            link_candidate='panda_2_leftfinger' if side == 1 else 'panda_2_rightfinger',
            finger_from_sensor_candidate=sensor_transform(points, side, offset/2, body_z).tolist(),
            taxel_positions_m=points.tolist(), taxel_order_verified=False)
    samples = [json.loads(line) for line in (session/'tactile/samples.jsonl').read_text().splitlines()]
    records, distinct, rejected = replay(samples, model)
    snapshot_path = root/'calibration_handoff_20261017/results/robot_mount_snapshot_20261203_110819.json'
    reference = json.loads((session/'robot_latest.json').read_text())
    spans = {key:float(np.linalg.norm(points[36]-points[60])*1000) for key in model['modules']}
    report = dict(schema='paxini-mount-candidate-replay-v1', geometry_calibrated=False,
                  executable=False, full_object_pose_available=False,
                  source_session=str(session), source_snapshot=str(snapshot_path),
                  candidate_record_count=len(records), distinct_module_taxels=len(distinct),
                  per_module_distinct={k:sum(v['module']==k for v in distinct) for k in model['modules']},
                  rejected_frames=rejected, within_module_36_60_span_mm=spans,
                  contact_records=records, strongest_per_taxel=distinct,
                  reference_robot=reference, reference_base_from_hand=base_from_hand(reference).tolist(),
                  robot_frames=[dict(sequence=row['sequence'], base_from_hand=base_from_hand(row['robot']).tolist())
                                for row in samples if row.get('type') == 'sample' and row.get('robot')
                                and row['sequence'] in {r['sequence'] for r in records}],
                  current_snapshot=json.loads(snapshot_path.read_text()),
                  explanation='真实激活读数+假设安装外参的候选位置；每点使用自身采样时的位姿和开口。重复帧不是新测点。',
                  limitations=['每侧仅2个不同测点，不能保证唯一6D位姿',
                               '同侧两点相距约24mm；刚体安装变换不会消除此跨度，应核对编号或接触范围',
                               '候选基座位置受未知body Z、闭合中心偏置和安装朝向影响'])
    output.mkdir(parents=True)
    def save(name, value):
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    save('mount_candidate.json', model)
    save('contact_replay_candidate.json', report)
    write_urdf(output/'mount_candidate.urdf', model)
    write_ply(output/'contacts_base_candidate.ply', distinct)
    write_ply(output/'contact_observations_base_candidate.ply', records)
    template = Path(__file__).with_name('mount_candidate_preview.html').read_text()
    data = json.dumps(dict(model=model, report=report), ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    (output/'index.html').write_text(template.replace('__MOUNT_DATA__', data))
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--body-z-mm', type=float, default=58.4, help='未测机身底面hand Z占位值，仅预览')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    _, result = build(root, args.session.resolve(), args.output.resolve(), args.body_z_mm*.001)
    print(json.dumps({k:result[k] for k in ('candidate_record_count', 'distinct_module_taxels',
                     'per_module_distinct', 'geometry_calibrated', 'executable')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
