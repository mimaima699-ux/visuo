#!/usr/bin/env python3
"""Offline threshold sensitivity audit; never changes capture or robot settings."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def audit(session):
    folder = Path(session) / 'tactile'
    baseline = json.loads((folder / 'baseline.json').read_text())
    rows = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r.get('type') == 'sample']
    if not rows:
        raise ValueError('没有原始采样')
    result = dict(schema='offline-contact-threshold-audit-v1', session=str(Path(session).resolve()),
                  frames=len(rows), executable=False, settings_changed=False, modules={})
    for key in ('13', '17'):
        zero = np.asarray(baseline['baseline'][key]['points'], dtype=float)
        raw = np.asarray([r['modules'][key]['distributed_force_n'] for r in rows], dtype=float)
        idle = np.asarray([r[key]['distributed_force_n'] for r in baseline['baseline_raw']], dtype=float)
        if raw.shape != (len(rows), 135, 3) or idle.ndim != 3 or idle.shape[1:] != (135, 3):
            raise ValueError('原始数据应为135个三轴测点')
        if not all(np.isfinite(a).all() for a in (zero, raw, idle)):
            raise ValueError('存在非有限数据')
        delta = raw - zero
        checks = []
        for threshold in (.1, .2, .3):
            # No module contact gate: isolate how many signals exist before filtering.
            active = delta[:, :, 2] >= threshold - 1e-8
            counts = active.sum(axis=0)
            idle_active = (idle - zero)[:, :, 2] >= threshold - 1e-8
            checks.append(dict(threshold_decoded_n=threshold,
                               any_response_indices=np.flatnonzero(counts).tolist(),
                               repeated_at_least_3_frames_indices=np.flatnonzero(counts >= 3).tolist(),
                               per_taxel_frames={str(i): int(counts[i]) for i in np.flatnonzero(counts)},
                               peak_simultaneous_taxels=int(active.sum(axis=1).max()),
                               baseline_frames_with_any_response=int(idle_active.any(axis=1).sum()),
                               baseline_frame_count=len(idle)))
        result['modules'][key] = dict(
            current_module_thresholds=sorted({r['detection'][key]['on_threshold_n'] for r in rows}),
            thresholds=checks,
            peak_absolute_delta_by_axis=abs(delta).max(axis=(0, 1)).tolist())
    events = Path(session) / 'control/events.jsonl'
    if events.exists():
        records = [json.loads(line) for line in events.read_text().splitlines()]
        steps = [r for r in records if r.get('type') == 'step_result']
        result['motion'] = dict(event_counts=dict(Counter(r['type'] for r in records)),
                                steps=[dict(actual_closure_mm=r['actual_closure_m'] * 1000,
                                            goal_width_mm=r['goal_width_m'] * 1000,
                                            actual_width_mm=r['robot']['width_m'] * 1000,
                                            interrupted=r.get('interrupted'), action=r.get('action'))
                                       for r in steps])
    result['limits'] = ['离线敏感度比较，不等于新阈值已验证',
                        '重复3帧可不连续，不代表独立空间点或可靠接触',
                        '基线为历史同一数据，不能代表当前空载噪声；解码力单位未独立标定',
                        '未应用同步/模块接触门控，只比较原始法向变化；不是最终合格点云']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.session)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    for key, module in result['modules'].items():
        for row in module['thresholds']:
            print(key, row['threshold_decoded_n'], 'any=', len(row['any_response_indices']),
                  'repeated=', len(row['repeated_at_least_3_frames_indices']),
                  'idle_frames=', row['baseline_frames_with_any_response'])


if __name__ == '__main__':
    main()
