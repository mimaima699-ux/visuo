#!/usr/bin/env python3
"""Compare labeled manual presses in a provisional vendor coordinate frame."""
import argparse
import json
from pathlib import Path

import numpy as np

from tactile_local import load_candidate


def analyze_positions(samples_path, baseline_path, marker_path, candidate_path, through_sequence=None):
    marker = json.loads(Path(marker_path).read_text(encoding='utf-8'))
    baseline = json.loads(Path(baseline_path).read_text(encoding='utf-8'))
    if baseline['session_id'] != marker['session_id']:
        raise ValueError('位置标记与空载基线会话不符')
    model, points, digest = load_candidate(candidate_path)
    key = str(marker['module_id'])
    diagnostic = baseline.get('schema') == 'paxini-manual-diagnostic-v1'
    if diagnostic:
        if baseline.get('control_eligible') is not False:
            raise ValueError('诊断基线必须明确禁止控制')
        ids = set(baseline['baseline'])
        if len(ids) != 2 or key not in ids or any(not k.isdigit() or not 0 <= int(k) < 20 for k in ids):
            raise ValueError('诊断标记需要对应实际两个模块之一')
        other = next(iter(ids-{key}))
        if str(marker.get('other_module_id', other)) != other:
            raise ValueError('位置标记的另一侧接口与基线不符')
    else:
        if key not in ('13', '17'):
            raise ValueError('需要已核对的模块13或17，或实际接口的只读诊断基线')
        other = '17' if key == '13' else '13'
    zero = np.asarray(baseline['baseline'][key]['points'], dtype=float)
    if zero.shape != (135, 3) or not np.isfinite(zero).all():
        raise ValueError('基线坐标维度/数值无效')
    threshold = np.asarray(baseline['baseline'][key]['taxel_on_n'], dtype=float)
    if threshold.shape != (135,) or not np.isfinite(threshold).all() or np.any(threshold <= 0):
        raise ValueError('测点阈值无效')
    rows, seen, invalid = [], set(), []
    lines = Path(samples_path).read_text(encoding='utf-8').splitlines()
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if i == len(lines) - 1:
                break  # Concurrent capture may be writing the final JSON line.
            raise
        expected_type = 'diagnostic_sample' if diagnostic else 'sample'
        if row.get('type') != expected_type or row.get('session_id') != marker['session_id']:
            continue
        sequence = row['sequence']
        if sequence <= marker['after_sequence'] or (through_sequence is not None and sequence > through_sequence):
            continue
        if sequence in seen:
            continue
        seen.add(sequence)
        if diagnostic:
            from tactile_diagnostic_capture import validate_display_packet
            try:
                validate_display_packet(row, row['sample_finished_monotonic_s'])
            except (ValueError, KeyError, TypeError) as exc:
                invalid.append(dict(sequence=sequence, reason=str(exc)))
                continue
        delta = np.asarray(row['modules'][key]['distributed_force_n'], dtype=float) - zero
        if delta.shape != (135, 3) or not np.isfinite(delta).all():
            raise ValueError('测点数据无效')
        weights = np.where(delta[:, 2] >= np.maximum(.3, threshold)-1e-8,
                           np.maximum(delta[:, 2], 0), 0)
        rows.append((row, weights))
    rows.sort(key=lambda pair: pair[0]['sequence'])
    groups = []
    for row, weights in rows:
        if not np.any(weights):
            continue
        if (not groups or row['sample_started_monotonic_s'] -
                groups[-1][-1][0]['sample_finished_monotonic_s'] > 1.):
            groups.append([])
        groups[-1].append((row, weights))
    segments = []
    for group in groups:
        weights = np.sum([w for _, w in group], axis=0)
        segments.append(dict(sequence_range=[group[0][0]['sequence'], group[-1][0]['sequence']],
                             responding_frames=len(group),
                             duration_s=group[-1][0]['sample_finished_monotonic_s']-group[0][0]['sample_started_monotonic_s'],
                             weighted_center_sensor_m_assumed=np.average(points, axis=0, weights=weights).tolist(),
                             active_taxel_indices=np.flatnonzero(weights).tolist(),
                             other_module_peak_signal_n=max(r['detection'][other]['signal_n'] for r, _ in group)))
    expected = marker['positions_in_order']
    distinct = len(segments) == len(expected)
    if distinct:
        for label, segment in zip(expected, segments):
            segment['position_label_assumed_from_order'] = label
    adequate = distinct and not invalid and all(s['responding_frames'] >= 3 and s['other_module_peak_signal_n'] < .5 for s in segments)
    differences = None
    if distinct and len(segments) == 3:
        centers = np.array([s['weighted_center_sensor_m_assumed'] for s in segments])
        differences = dict(second_minus_first_m_assumed=(centers[1]-centers[0]).tolist(),
                           third_minus_midpoint_m_assumed=(centers[2]-(centers[0]+centers[1])/2).tolist())
        if expected == ['tip', 'wrist', 'right']:
            differences.update(tip_minus_wrist_m_assumed=(centers[0]-centers[1]).tolist(),
                               right_minus_midpoint_m_assumed=differences['third_minus_midpoint_m_assumed'])
    return dict(schema='visuo-manual-layout-check-v1',
                status='relative_positions_need_review' if adequate else 'incomplete_or_unisolated_press_segments',
                module_id=int(key), session_id=marker['session_id'], candidate_model=model['model'],
                other_module_id=int(other), input_mode='manual_diagnostic' if diagnostic else 'formal_record_review',
                invalid_frames=invalid, control_eligible=False,
                candidate_sha256=digest, analyzed_sample_count=len(rows),
                through_sequence=rows[-1][0]['sequence'] if rows else None,
                expected_positions=expected, segments=segments, relative_directions=differences,
                geometry_calibrated=False, mounting_verified=False, executable=False,
                explanation='根据用户按压顺序标注候选坐标；手指接触区域较宽且实际位置未测量，不能自动批准米制布局或安装外参。')


def main():
    parser = argparse.ArgumentParser(description='只读分析按位置轻按记录，核对候选布局的相对方向')
    for name in ('samples', 'baseline', 'marker', 'candidate', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--through-sequence', type=int)
    args = parser.parse_args()
    result = analyze_positions(args.samples, args.baseline, args.marker, args.candidate, args.through_sequence)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(result['status'], '检测到 {} 段空间响应'.format(len(result['segments'])))


if __name__ == '__main__':
    main()
