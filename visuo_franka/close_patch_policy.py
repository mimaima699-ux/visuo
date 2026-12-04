"""Quality and force bounds for automatic close, press and contact-patch capture."""
import numpy as np

from tactile_core import validate_packet

MODULES = ('13', '17')
MIN_WIDTH_M = .020
MAX_CLOSURE_M = .020
MAX_AFTER_CONTACT_M = .003
HARD_RESULTANT_N, HARD_SUM_N, HARD_TAXEL_N = 3., 6., 1.5
SOFT_RESULTANT_N, SOFT_SUM_N, SOFT_TAXEL_N = 2.4, 4.5, 1.2


def safety_config():
    return dict(schema='close-patch-safety-v2', resultant_n=HARD_RESULTANT_N,
                normal_sum_n=HARD_SUM_N, taxel_n=HARD_TAXEL_N)


def metrics(packet):
    result = {}
    for k in MODULES:
        d = packet['detection'][k]
        normals = np.asarray(d['positive_normal_delta_n'], dtype=float)
        resultant = np.asarray(d['resultant_delta_n'], dtype=float)
        if normals.shape != (135,) or not np.isfinite(normals).all() or np.any(normals < 0):
            raise ValueError('触觉法向阵列无效')
        indices = d['active_taxel_indices']
        # Coordinates are useful only for genuinely positive, above-noise taxels.
        active = sorted({i for i in indices if d['contact'] and
                         normals[i] >= max(.2, d['on_threshold_n'])-1e-8})
        result[k] = dict(active=active, count=len(active), resultant_n=float(np.linalg.norm(resultant)),
                         normal_sum_n=float(normals.sum()), taxel_max_n=float(normals.max()))
    return result


def force_reason(packet, soft=False):
    m = metrics(packet)
    r, s, t = ((SOFT_RESULTANT_N, SOFT_SUM_N, SOFT_TAXEL_N) if soft else
               (HARD_RESULTANT_N, HARD_SUM_N, HARD_TAXEL_N))
    for k, v in m.items():
        if v['resultant_n'] >= r or v['normal_sum_n'] >= s or v['taxel_max_n'] >= t:
            return ('pressure_target_' if soft else 'patch_overload_')+k
    return None


class PatchQuality:
    def __init__(self):
        self.last_sequence = -1
        self.accepted = 0
        self.first_stamp = self.last_stamp = None
        self.confirmed = False
        self.last_collected_sequence = -1
        self.ids = {k: set() for k in MODULES}
        self.side_frames = {k: 0 for k in MODULES}
        self.last_side_stamp = {k: None for k in MODULES}

    def update(self, packet, collecting=False):
        m = metrics(packet)
        good = any(m[k]['count'] >= 1 for k in MODULES)
        if packet['sequence'] > self.last_sequence:
            self.last_sequence = packet['sequence']
        if collecting and good and packet['sequence'] > self.last_collected_sequence:
            self.last_collected_sequence = packet['sequence']
            stamp = packet['sample_finished_monotonic_s']
            if self.first_stamp is None:
                self.first_stamp = stamp
            self.last_stamp = stamp
            self.accepted += 1
            for k in MODULES:
                self.ids[k].update(m[k]['active'])
                if m[k]['count']:
                    self.side_frames[k] += 1
                    self.last_side_stamp[k] = stamp
        self.confirmed = all(n >= 3 for n in self.side_frames.values())
        return good

    @property
    def complete(self):
        return (self.confirmed and self.accepted >= 12 and self.first_stamp is not None and
                self.last_stamp-self.first_stamp >= 2.5)

    def report(self):
        return dict(complete=self.complete, accepted_contact_frames=self.accepted,
                    side_contact_frames=dict(self.side_frames),
                    both_sides_responded=self.confirmed,
                    simultaneous_bilateral_contact_required=False,
                    sufficient_for_pose=False,
                    distinct_taxels={k: len(v) for k,v in self.ids.items()},
                    accepted_span_s=0. if self.first_stamp is None else self.last_stamp-self.first_stamp,
                    full_object_pose_available=False)


def checked_packet(packet, now, session):
    validate_packet(packet, now=now, expected_session=session)
    if packet.get('patch_safety_enabled') is not True:
        raise RuntimeError('采集器未启用本轮独立过载锁存')
    if packet.get('patch_safety_limits') != safety_config():
        raise RuntimeError('采集器与控制器力限版本不一致，禁止闭合')
    event = packet.get('patch_safety_event')
    if event is not None:
        raise RuntimeError('曾发生触觉过载：'+event['reason'])
    reason = force_reason(packet)
    if reason:
        raise RuntimeError(reason)
    return packet
