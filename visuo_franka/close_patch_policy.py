"""Quality and force bounds for automatic close, press and contact-patch capture."""
import numpy as np

from tactile_core import validate_packet

MODULES = ('13', '17')
MIN_WIDTH_M = .020
MAX_CLOSURE_M = .020
MAX_AFTER_CONTACT_M = .003
HARD_RESULTANT_N, HARD_SUM_N, HARD_TAXEL_N = 3., 6., 1.5
SOFT_RESULTANT_N, SOFT_SUM_N, SOFT_TAXEL_N = 2.4, 4.5, 1.2


def pressure_target_config(bilateral=False, contact=False):
    # These are nominal values from the existing adapter decoder, not an
    # independently calibrated physical force or a gripper motor-force command.
    if contact:
        return dict(schema='close-patch-bilateral-contact-v1',
                    metric='same_sample_active_positive_normal_on_both_pads', target_n=.3,
                    valid_taxel_min_n=.3, confirmation_frames=3,
                    force_unit='adapter_decoded_nominal_n', force_unit_calibrated=False,
                    single_pad_soft_limits=dict(resultant_n=SOFT_RESULTANT_N,
                        normal_sum_n=SOFT_SUM_N, taxel_n=SOFT_TAXEL_N))
    if bilateral:
        return dict(schema='close-patch-bilateral-pressure-target-v1',
                    metric='min_of_two_pad_peak_positive_normals', target_n=1.1,
                    valid_taxel_min_n=.3, force_unit='adapter_decoded_nominal_n',
                    force_unit_calibrated=False, single_pad_soft_limits=dict(
                        resultant_n=SOFT_RESULTANT_N, normal_sum_n=SOFT_SUM_N,
                        taxel_n=SOFT_TAXEL_N))
    return dict(schema='close-patch-pressure-target-v1',
                metric='max_positive_normal_delta_per_taxel', target_n=1.,
                valid_taxel_min_n=.3, force_unit='adapter_decoded_nominal_n',
                force_unit_calibrated=False)


def safety_config():
    return dict(schema='close-patch-safety-v2', resultant_n=HARD_RESULTANT_N,
                normal_sum_n=HARD_SUM_N, taxel_n=HARD_TAXEL_N)


class PatchSafetyError(RuntimeError):
    def __init__(self, packet, reason):
        import json
        self.diagnostic = dict(reason=reason, sequence=packet['sequence'],
                               limits=safety_config(), metrics=metrics(packet),
                               resultant_delta_n={k:packet['detection'][k]['resultant_delta_n'] for k in MODULES},
                               latched_event=packet.get('patch_safety_event'))
        # Do not print the entire latched sensor frame in the terminal.
        display = {k:v for k,v in self.diagnostic.items() if k!='latched_event'}
        super().__init__('触觉安全预检未通过：'+json.dumps(display, ensure_ascii=False))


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


def force_limit_diagnostic(packet, reason):
    """Explain which independent bound stopped deepening, including summed load."""
    key = reason.rsplit('_', 1)[1]
    limits = dict(resultant_n=SOFT_RESULTANT_N, normal_sum_n=SOFT_SUM_N,
                  taxel_max_n=SOFT_TAXEL_N)
    value = metrics(packet)[key]
    return dict(module_id=key, metrics=value,
                exceeded={name:dict(value=value[name], limit=limit)
                          for name, limit in limits.items() if value[name] >= limit})


def current_pressure_target(packet, bilateral=False, contact=False):
    values = metrics(packet)
    if contact:
        active_peaks = {k:max((packet['detection'][k]['positive_normal_delta_n'][i]
                              for i in v['active']), default=0.) for k,v in values.items()}
        if not all(v >= .3-1e-8 for v in active_peaks.values()):
            return None
        key = min(active_peaks, key=active_peaks.get)
        index = max(values[key]['active'], key=lambda i:packet['detection'][key]['positive_normal_delta_n'][i])
        return dict(reason='bilateral_contact', module_id=key,
                    taxel_index=index, normal_delta_n=active_peaks[key],
                    per_side_peak_n=active_peaks)
    if bilateral:
        # The weaker PAD's peak, never the smallest of all 270 taxels. Both
        # pads must respond in the same sample, not at unrelated past times.
        if not all(v['count'] and v['taxel_max_n'] >= pressure_target_config(True)['target_n']-1e-8
                   for v in values.values()):
            return None
        key = min(values, key=lambda k: values[k]['taxel_max_n'])
        return dict(reason='bilateral_force_target', module_id=key,
                    taxel_index=int(np.argmax(packet['detection'][key]['positive_normal_delta_n'])),
                    normal_delta_n=values[key]['taxel_max_n'],
                    per_side_peak_n={k:v['taxel_max_n'] for k,v in values.items()})
    for k, v in values.items():
        if v['taxel_max_n'] >= pressure_target_config()['target_n']-1e-8:
            normals = packet['detection'][k]['positive_normal_delta_n']
            return dict(reason='taxel_force_target_'+k, module_id=k,
                        taxel_index=int(np.argmax(normals)), normal_delta_n=v['taxel_max_n'])
    return None


class PressureTargetLatch:
    """Keep a short target crossing until control sees it, also across release.

    A new closure ignores events older than its first sample; a scan can thus
    reuse one acquisition session without clearing the independent overload.
    """
    def __init__(self, bilateral=False, contact=False):
        self.bilateral = bilateral or contact
        self.contact = contact
        self.event = None
        self.active = False
        self.limit_event = None
        self.limit_active = False
        self.last_sequence = -1

    def update(self, packet):
        crossing = current_pressure_target(packet, self.bilateral, self.contact)
        if self.contact and crossing and self.active and packet['sequence'] > self.last_sequence+1:
            self.active = False
        if crossing and not self.active:
            self.event = dict(crossing, sequence=packet['sequence'],
                              session_id=packet['session_id'],
                              sample_finished_monotonic_s=packet['sample_finished_monotonic_s'])
            if self.contact:
                self.event['confirmation_samples'] = []
        if (self.contact and crossing and packet['sequence'] > self.last_sequence and
                len(self.event['confirmation_samples']) < 3):
            # Stop on the first bilateral frame. Confirm while stopped, retaining
            # the same-frame proof even if latest.json skips a short response.
            evidence = dict(sequence=packet['sequence'],
                sample_finished_monotonic_s=packet['sample_finished_monotonic_s'],
                sides={k:dict(source_module_id=packet['modules'][k].get('source_module_id', int(k)),
                    threshold_n=max(.3, packet['detection'][k]['on_threshold_n']),
                    active_normal_n={str(i):packet['detection'][k]['positive_normal_delta_n'][i]
                                     for i in metrics(packet)[k]['active']}) for k in MODULES})
            self.event = dict(self.event,
                              confirmation_samples=self.event['confirmation_samples']+[evidence])
        self.active = crossing is not None
        self.last_sequence = packet['sequence']
        result = dict(packet, pressure_target_config=pressure_target_config(self.bilateral, self.contact),
                      pressure_target_event=self.event)
        if self.bilateral:
            # A weak/missing pad must not hide a brief load on the strong pad.
            reason = force_reason(packet, soft=True)
            if reason and not self.limit_active:
                self.limit_event = dict(reason=reason, sequence=packet['sequence'],
                    session_id=packet['session_id'],
                    sample_finished_monotonic_s=packet['sample_finished_monotonic_s'],
                    metrics=metrics(packet), diagnostic=force_limit_diagnostic(packet, reason))
            self.limit_active = reason is not None
            result['pressure_limit_event'] = self.limit_event
        return result


def checked_pressure_target(packet, bilateral=False, contact=False):
    bilateral = bilateral or contact
    if packet.get('pressure_target_config') != pressure_target_config(bilateral, contact):
        raise RuntimeError('采集器与执行器目标不一致；--press-to-force/--bilateral-pressure/--bilateral-contact必须两端一致')
    if 'pressure_target_event' not in packet:
        raise RuntimeError('采集器缺少加压力目标锁存')
    if any(d['on_threshold_n'] < .3-1e-8 for d in packet['detection'].values()):
        raise RuntimeError('加压采点的有效测点门限不得低于0.3（现解码单位）')
    event = packet['pressure_target_event']
    if event is not None:
        if (event.get('session_id') != packet['session_id'] or
                type(event.get('sequence')) is not int or
                not 1 <= event['sequence'] <= packet['sequence'] or
                event.get('module_id') not in MODULES or
                event.get('reason') != ('bilateral_contact' if contact else 'bilateral_force_target' if bilateral else 'taxel_force_target_'+event['module_id']) or
                type(event.get('taxel_index')) is not int or not 0 <= event['taxel_index'] < 135 or
                not isinstance(event.get('normal_delta_n'), (float, int)) or
                not np.isfinite(event['normal_delta_n']) or event['normal_delta_n'] < pressure_target_config(bilateral, contact)['target_n']-1e-8 or
                not isinstance(event.get('sample_finished_monotonic_s'), (float, int)) or
                not np.isfinite(event['sample_finished_monotonic_s']) or
                event['sample_finished_monotonic_s'] > packet['sample_finished_monotonic_s']):
            raise RuntimeError('加压力目标锁存数据无效')
        if bilateral:
            peaks = event.get('per_side_peak_n', {})
            if (set(peaks) != set(MODULES) or
                    any(type(v) not in (int, float) or not np.isfinite(v) or v < pressure_target_config(bilateral, contact)['target_n']-1e-8
                        for v in peaks.values()) or
                    abs(min(peaks.values())-event['normal_delta_n']) > 1e-8 or
                    abs(peaks[event['module_id']]-event['normal_delta_n']) > 1e-8):
                raise RuntimeError('双侧加压力目标缺少同帧双侧峰值')
        if contact:
            samples = event.get('confirmation_samples')
            if not isinstance(samples, list) or not 1 <= len(samples) <= 3:
                raise RuntimeError('双侧接触缺少确认帧证据')
            previous_seq, previous_stamp = event['sequence']-1, -float('inf')
            for index, sample in enumerate(samples):
                seq, stamp = sample.get('sequence'), sample.get('sample_finished_monotonic_s')
                if (type(seq) is not int or not previous_seq < seq <= packet['sequence'] or
                        (index == 0 and seq != event['sequence']) or
                        (index > 0 and seq != previous_seq+1) or
                        type(stamp) not in (int, float) or not np.isfinite(stamp) or
                        not previous_stamp < stamp <= packet['sample_finished_monotonic_s'] or
                        (index == 0 and stamp != event['sample_finished_monotonic_s']) or
                        not isinstance(sample.get('sides'), dict) or set(sample['sides']) != set(MODULES)):
                    raise RuntimeError('双侧接触确认帧顺序或时间无效')
                for k, side in sample['sides'].items():
                    threshold, active = side.get('threshold_n'), side.get('active_normal_n')
                    if (type(side.get('source_module_id')) is not int or
                            side['source_module_id'] != packet['modules'][k].get('source_module_id', int(k)) or
                            type(threshold) not in (int, float) or not np.isfinite(threshold) or
                            threshold < max(.3, packet['detection'][k]['on_threshold_n'])-1e-8 or
                            not isinstance(active, dict) or not active or
                            any(not isinstance(i, str) or not i.isdigit() or not 0 <= int(i) < 135 or
                                type(v) not in (int, float) or not np.isfinite(v) or v < threshold-1e-8
                                for i,v in active.items())):
                        raise RuntimeError('双侧接触确认帧缺少有效测点或接口不一致')
                previous_seq, previous_stamp = seq, stamp
            first_sides = samples[0]['sides']
            if (any(abs(max(side['active_normal_n'].values())-event['per_side_peak_n'][k]) > 1e-8
                    for k,side in first_sides.items()) or
                    first_sides[event['module_id']]['active_normal_n'].get(str(event['taxel_index'])) != event['normal_delta_n']):
                raise RuntimeError('双侧接触峰值与同帧测点证据不符')
    if bilateral:
        if 'pressure_limit_event' not in packet:
            raise RuntimeError('双侧模式缺少单侧加压上限锁存')
        limit = packet['pressure_limit_event']
        if limit is not None:
            if (limit.get('session_id') != packet['session_id'] or
                    type(limit.get('sequence')) is not int or not 1 <= limit['sequence'] <= packet['sequence'] or
                    type(limit.get('sample_finished_monotonic_s')) not in (int, float) or
                    not np.isfinite(limit['sample_finished_monotonic_s']) or
                    limit['sample_finished_monotonic_s'] > packet['sample_finished_monotonic_s'] or
                    limit.get('reason') not in ['pressure_target_'+k for k in MODULES]):
                raise RuntimeError('双侧模式单侧上限锁存数据无效')
            saved = limit.get('metrics')
            if not isinstance(saved, dict) or set(saved) != set(MODULES):
                raise RuntimeError('双侧模式单侧上限锁存缺少受力证据')
            for value in saved.values():
                if (not isinstance(value, dict) or any(
                        type(value.get(k)) not in (int, float) or
                        not np.isfinite(value[k]) or value[k] < 0
                        for k in ('resultant_n', 'normal_sum_n', 'taxel_max_n'))):
                    raise RuntimeError('双侧模式单侧上限锁存受力证据无效')
            side = saved[limit['reason'].rsplit('_', 1)[1]]
            if not (side['resultant_n'] >= SOFT_RESULTANT_N or
                    side['normal_sum_n'] >= SOFT_SUM_N or side['taxel_max_n'] >= SOFT_TAXEL_N):
                raise RuntimeError('双侧模式单侧上限锁存受力未达到上限')
    return packet


def pressure_stop_reason(packet, first_sequence, bilateral=False, contact=False):
    # Independent limits take priority over either target definition.
    reason = force_reason(packet, soft=True)
    if reason:
        return reason
    if bilateral or contact:
        limit = packet['pressure_limit_event']
        if limit is not None and limit['sequence'] >= first_sequence:
            return limit['reason']
    crossing = current_pressure_target(packet, bilateral, contact)
    if crossing:
        return crossing['reason']
    event = packet['pressure_target_event']
    if event is not None and event['sequence'] >= first_sequence:
        return event['reason']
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
        raise PatchSafetyError(packet, '曾发生触觉过载：'+event['reason'])
    reason = force_reason(packet)
    if reason:
        raise PatchSafetyError(packet, reason)
    return packet
