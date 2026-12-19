"""Optional release hysteresis check using measured retreat and force decay.

The raw baseline, force limits and safety latch remain authoritative. A frozen
released reference is used only to guard the open-gripper transfer; it never
changes contact points, capture data or the next closure's force calibration.
"""
import numpy as np

from close_patch_policy import MODULES, checked_packet
from tactile_core import force_arrays


def relative_unload_config():
    return dict(schema='relative-unload-v1', force_unit='adapter_decoded_nominal_n',
                force_unit_calibrated=False, min_total_opening_m=.004,
                min_each_finger_opening_m=.0015, past_first_spatial_contact_m=.001,
                loaded_taxel_min=.3, loaded_frames_per_side=3,
                minimum_drop=.2, minimum_drop_fraction=.6,
                max_residual_taxel=.2, max_residual_resultant_norm=1.,
                stable_span_s=.5, stable_frames=5, stable_range=.1,
                new_taxel_change=.2, new_resultant_change=.3,
                fixed_object_required=True)


def fingers(state):
    value = np.asarray(state['finger_positions_m'], dtype=float)
    if (value.shape != (2,) or not np.isfinite(value).all() or
            np.any(value < 0) or np.any(value > .041) or
            abs(float(value.sum())-state['width_m']) > .00015):
        raise RuntimeError('相对卸载：夹指位置与总开口不一致')
    return value


def synchronized(packet, state):
    middle = (packet['sample_started_monotonic_s']+packet['sample_finished_monotonic_s'])/2
    return all(abs(state[k]-middle) <= .15 for k in
               ('arm_received_monotonic_s', 'gripper_received_monotonic_s'))


class RelativeUnload:
    def __init__(self, loading, release_start, session):
        self.session, self.config = session, relative_unload_config()
        self.start_fingers = fingers(release_start)
        self.first_contact_fingers = None
        self.peaks = {k: np.zeros(135) for k in MODULES}
        self.loaded = {k: np.zeros(135, dtype=bool) for k in MODULES}
        self.loaded_frames = {k: 0 for k in MODULES}
        self.history, self.last_sequence, self.reference = [], -1, None
        seen, previous = set(), -1
        for packet, state in loading:
            checked_packet(packet, packet['sample_finished_monotonic_s'], session)
            if packet['sequence'] < previous:
                raise RuntimeError('相对卸载：加载历史序号倒退')
            previous = packet['sequence']
            if packet['sequence'] in seen or not synchronized(packet, state):
                continue
            seen.add(packet['sequence'])
            spatial = False
            for k in MODULES:
                values = np.asarray(packet['detection'][k]['positive_normal_delta_n'])
                threshold = max(self.config['loaded_taxel_min'],
                                packet['detection'][k]['on_threshold_n'])
                if np.any(values >= threshold-1e-8):
                    self.loaded_frames[k] += 1
                    self.peaks[k] = np.maximum(self.peaks[k], values)
                    self.loaded[k] |= values >= threshold-1e-8
                    spatial = True
            if spatial and self.first_contact_fingers is None:
                self.first_contact_fingers = fingers(state)

    def report_reference(self):
        return dict(config=self.config,
                    released_reference=None if self.reference is None else {
                        k:dict(points=v[0].tolist(), resultant=v[1].tolist())
                        for k, v in self.reference.items()},
                    raw_baseline_changed=False, hard_safety_latch_cleared=False)

    def _assess(self, packet, state):
        cfg = self.config
        actual = fingers(state)
        retreat = actual-self.start_fingers
        report = dict(candidate=False, reasons=[], loaded_frames=dict(self.loaded_frames),
                      opening_each_m=retreat.tolist(), opening_total_m=float(retreat.sum()),
                      stable_frames=0, stable_span_s=0., modules={})
        if not synchronized(packet, state):
            report['reasons'].append('robot_tactile_skew')
        if any(n < cfg['loaded_frames_per_side'] for n in self.loaded_frames.values()):
            report['reasons'].append('no_reliable_spatial_loading_on_both_sides')
        if (retreat.sum() < cfg['min_total_opening_m']-1e-8 or
                np.any(retreat < cfg['min_each_finger_opening_m']-1e-8)):
            report['reasons'].append('insufficient_measured_retreat')
        if self.first_contact_fingers is None or np.any(
                actual-self.first_contact_fingers < cfg['past_first_spatial_contact_m']-1e-8):
            report['reasons'].append('not_past_first_spatial_contact')
        for k in MODULES:
            d = packet['detection'][k]
            current = np.asarray(d['positive_normal_delta_n'])
            peak = self.peaks[k]
            loaded = self.loaded[k]
            required = np.maximum(cfg['minimum_drop'], cfg['minimum_drop_fraction']*peak)
            drop = peak-current
            removed = bool(loaded.any() and np.all(drop[loaded] >= required[loaded]-1e-8))
            residual = float(current.max())
            resultant = float(np.linalg.norm(d['resultant_delta_n']))
            report['modules'][k] = dict(loaded_taxels=int(loaded.sum()),
                peak_normal=float(peak.max()), force_drop_confirmed=removed,
                residual_taxel_max=residual, residual_resultant_norm=resultant)
            if not removed:
                report['reasons'].append('force_not_reduced_'+k)
            if residual > cfg['max_residual_taxel']+1e-8:
                report['reasons'].append('spatial_residual_'+k)
            if resultant > cfg['max_residual_resultant_norm']+1e-8:
                report['reasons'].append('resultant_residual_'+k)
        return report

    def observe(self, packet, state, now):
        checked_packet(packet, now, self.session)
        if packet['sequence'] < self.last_sequence:
            raise RuntimeError('相对卸载：触觉序号倒退')
        report = self._assess(packet, state)
        if packet['sequence'] == self.last_sequence:
            report['reasons'].append('duplicate_sequence')
            return report
        self.last_sequence = packet['sequence']
        if report['reasons']:
            self.history = []
            return report
        stamp = packet['sample_finished_monotonic_s']
        raw = {k: force_arrays(packet['modules'][k]) for k in MODULES}
        self.history.append((stamp, raw))
        # Keep just enough for a continuous half-second window, also at high Hz.
        while len(self.history) > 2 and self.history[1][0] <= stamp-self.config['stable_span_s']:
            self.history.pop(0)
        span = stamp-self.history[0][0]
        stable = True
        ranges = {}
        for k in MODULES:
            points = np.stack([h[1][k][0] for h in self.history])
            resultants = np.stack([h[1][k][1] for h in self.history])
            spread = float(max(np.ptp(points, axis=0).max(), np.ptp(resultants, axis=0).max()))
            ranges[k] = spread
            stable = stable and spread <= self.config['stable_range']+1e-8
        report.update(stable_frames=len(self.history), stable_span_s=span, stable_ranges=ranges)
        if stable and len(self.history) >= self.config['stable_frames'] and span >= self.config['stable_span_s']-1e-8:
            # Freeze, do not track the reference towards a later sustained load.
            if self.reference is None:
                self.reference = {k: (np.median(np.stack([h[1][k][0] for h in self.history]), axis=0),
                                      np.median(np.stack([h[1][k][1] for h in self.history]), axis=0))
                                  for k in MODULES}
            report['candidate'] = True
        else:
            report['reasons'].append('waiting_for_stable_released_force')
        return report

    def require(self, packet, now):
        checked_packet(packet, now, self.session)
        if self.reference is None:
            raise RuntimeError('相对卸载尚未完成距离/回落/稳定核验')
        for k in MODULES:
            points, resultant = force_arrays(packet['modules'][k])
            old_points, old_resultant = self.reference[k]
            d = packet['detection'][k]
            if (np.max(np.abs(points-old_points)) >= self.config['new_taxel_change']-1e-8 or
                    np.max(np.abs(resultant-old_resultant)) >= self.config['new_resultant_change']-1e-8 or
                    max(d['positive_normal_delta_n']) > self.config['max_residual_taxel']+1e-8 or
                    np.linalg.norm(d['resultant_delta_n']) > self.config['max_residual_resultant_norm']+1e-8):
                raise RuntimeError('相对卸载后出现新受力或偏移增大：模块'+k)


def review_session(session):
    """Replay logged transitions only; never infer missing opening/loading data."""
    import json
    from pathlib import Path
    from tactile_scan_policy import require_unloaded, UnloadNotConfirmed
    session = Path(session)
    control = session/'control'
    groups = {}
    for line in (control/'events.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get('type') not in ('release', 'unload_check'):
            continue
        key = str(row['site']['index'])
        group = groups.setdefault(key, dict(start=None, checks=[]))
        if row['type'] == 'release' and row['detail']['type'] == 'release_start':
            group['start'] = row['detail']['robot']
        if row['type'] == 'unload_check':
            group['checks'].append(row)
    sites = {}
    for key, group in groups.items():
        if group['start'] is None or not group['checks']:
            sites[key] = dict(status='missing_release_or_post_release_samples')
            continue
        history = []
        for line in (control/'sites'/key.zfill(2)/'events.jsonl').read_text().splitlines():
            row = json.loads(line)
            if 'tactile' in row and 'robot' in row:
                history.append((row['tactile'], row['robot']))
        session_id = group['checks'][0]['tactile']['session_id']
        check = RelativeUnload(history, group['start'], session_id)
        absolute, relative, last = 0, 0, None
        for row in group['checks']:
            packet = row['tactile']
            now = max(packet['sample_finished_monotonic_s'], row['robot']['arm_received_monotonic_s'],
                      row['robot']['gripper_received_monotonic_s'])
            # Errors intentionally propagate: a bad/saturated frame is not a
            # usable example of released hysteresis, even during offline replay.
            try:
                require_unloaded(packet, now, session_id)
            except UnloadNotConfirmed:
                pass
            else:
                absolute += 1
            last = check.observe(packet, row['robot'], now)
            relative += int(last['candidate'])
        sites[key] = dict(checked_frames=len(group['checks']), absolute_clear_frames=absolute,
                         relative_candidate_frames=relative, last_assessment=last)
    return dict(schema='relative-unload-offline-review-v1', session=str(session.resolve()),
                executable=False, hardware_accessed=False, settings_changed=False,
                config=relative_unload_config(), sites=sites,
                explanation='历史数据回放；相对候选不等于独立证实物理脱离，不用缺失信号推断成功。')


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from tactile_core import atomic_json
    parser = argparse.ArgumentParser(description='仅离线回放相对卸载判据，不连接传感器或机器人')
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review_session(args.session)
    atomic_json(args.output, result)
    for key, site in result['sites'].items():
        print('位置{}：原绝对通过帧{}，相对卸载候选帧{}；{}'.format(
            key, site.get('absolute_clear_frames', 0), site.get('relative_candidate_frames', 0),
            site.get('last_assessment', {}).get('reasons', [])))
