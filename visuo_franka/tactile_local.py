#!/usr/bin/env python3
"""Offline, provisional mapping to separate sensor frames; never robot geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_candidate(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != 'visuo-vendor-taxel-candidate-v1':
        raise ValueError('需要厂家测点候选坐标文件')
    if data.get('source_taxel_ids') != list(range(1, 136)):
        raise ValueError('厂家编号必须连续为 1–135，不能按空间坐标排序')
    points = np.asarray(data['taxel_positions_source_units'], dtype=float)
    scale = float(data['unit_scale_to_m_candidate'])
    if points.shape != (135, 3) or not np.isfinite(points).all():
        raise ValueError('需要 135×3 有限坐标')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('坐标单位换算无效')
    points = points * scale
    if len(np.unique(points, axis=0)) != 135 or np.max(np.linalg.norm(points, axis=1)) > .15:
        raise ValueError('测点重复或单位/尺寸异常')
    return data, points, hashlib.sha256(path.read_bytes()).hexdigest()


def analyze_local(events, candidate):
    info, points, digest = load_candidate(candidate)
    records, seen, count = [], set(), 0
    for filename in events:
        for line in Path(filename).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row.get('type') != 'stop' or not row.get('reason', '').startswith('contact_modules_'):
                continue
            packet = row['tactile']
            identity = (packet['session_id'], packet['sequence'])
            if identity in seen:
                continue
            seen.add(identity)
            count += 1
            for module_id, detection in packet['detection'].items():
                if module_id not in ('13', '17'):
                    raise ValueError('未知模块编号')
                if not detection['contact']:
                    continue
                indices = detection['active_taxel_indices']
                if (not isinstance(indices, list) or
                        any(type(i) is not int or not 0 <= i < 135 for i in indices) or
                        len(set(indices)) != len(indices)):
                    raise ValueError('激活编号必须是不重复的整数 0–134')
                forces = np.asarray(detection['positive_normal_delta_n'], dtype=float)
                if forces.shape != (135,) or not np.isfinite(forces).all() or np.any(forces < 0):
                    raise ValueError('法向变化数据无效')
                for index in indices:
                    records.append(dict(module_id=int(module_id),
                                        frame='module_{}_vendor_sensor'.format(module_id),
                                        taxel_index=index, vendor_taxel_id=index + 1,
                                        point_sensor_m_assumed=points[index].tolist(),
                                        positive_normal_delta_n=float(forces[index]),
                                        session_id=identity[0], sequence=identity[1],
                                        source_event_file=str(Path(filename).resolve())))
    return dict(schema='visuo-tactile-local-assumed-v1',
                status='provisional_sensor_local_contacts' if records else 'no_active_local_contacts',
                visual_used=False, geometry_calibrated=False, executable=False,
                full_object_pose_available=False, robot_base_cloud_available=False,
                candidate_model=info['model'], candidate_file=str(Path(candidate).resolve()),
                candidate_sha256=digest, vendor_source_sha256=info['sha256'],
                assumptions=['GEN3 layout assumed equal to selected GEN4 model',
                             'Serial index i assumed equal to vendor ID i+1',
                             'Vendor XYZ assumed millimetres',
                             'Same candidate layout assumed for modules 13 and 17'],
                explanation='各模块独立局部坐标；安装外参未知，不能合并为机器人基座或物体点云。',
                contact_event_count=count, contact_records=records)


def main():
    parser = argparse.ArgumentParser(description='待核验厂家布局下的触觉局部接触位置，不发送机器人指令')
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--events', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = analyze_local(args.events, args.candidate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        print('已保存 {}；{} 个局部接触点，安装及布局待核验'.format(args.output, len(result['contact_records'])))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, '分析失败: {}\n'.format(exc))


if __name__ == '__main__':
    main()
