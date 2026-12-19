"""Release proof from measured arm retreat and tactile fall, at fixed aperture."""
import numpy as np

from close_patch_policy import checked_packet, metrics
from tactile_core import force_arrays
from trajectory import transform


class ArmUnloadProof:
    def __init__(self, loading, start, retreat_direction):
        if not loading:
            raise ValueError('机械臂退离需要真实接触历史')
        self.session = loading[0][0]['session_id']
        self.start = transform(start['O_T_EE'])[:3, 3]
        self.width = start['width_m']
        self.direction = np.asarray(retreat_direction, dtype=float)
        if self.direction.shape != (3,) or not np.isclose(np.linalg.norm(self.direction), 1.):
            raise ValueError('退离方向无效')
        self.peaks = {k:np.zeros(135) for k in ('13', '17')}
        for packet, _ in loading:
            checked_packet(packet, packet['sample_finished_monotonic_s'], self.session)
            for k,v in metrics(packet).items():
                for i in v['active']:
                    self.peaks[k][i] = max(self.peaks[k][i], packet['detection'][k]['positive_normal_delta_n'][i])
        if not any(np.any(p >= .3-1e-8) for p in self.peaks.values()):
            raise ValueError('没有可靠空间接触点，不能建立退离证明')
        self.history, self.last_sequence, self.reference = [], -1, None

    def observe(self, packet, state, now):
        checked_packet(packet, now, self.session)
        delta = transform(state['O_T_EE'])[:3, 3]-self.start
        retreat = float(delta@self.direction)
        if abs(state['width_m']-self.width) > .00015 or np.linalg.norm(delta-retreat*self.direction) > .0003:
            raise RuntimeError('固定开口退离的开口或横向位移改变')
        if packet['sequence'] <= self.last_sequence:
            if packet['sequence'] < self.last_sequence:
                raise RuntimeError('机械臂退离触觉序号倒退')
            return False
        self.last_sequence = packet['sequence']
        middle = .5*(packet['sample_started_monotonic_s']+packet['sample_finished_monotonic_s'])
        low = bool(retreat >= .0003 and
            all(abs(state[k]-middle) <= .15 for k in ('arm_received_monotonic_s', 'gripper_received_monotonic_s')))
        for k,v in metrics(packet).items():
            values = np.asarray(packet['detection'][k]['positive_normal_delta_n'])
            loaded = self.peaks[k] >= .3-1e-8
            if np.any((~loaded) & (values >= max(.3, packet['detection'][k]['on_threshold_n'])-1e-8)):
                raise RuntimeError('退离时出现新的空间接触，停止而不继续换点')
            low = bool(low and values.max() <= .2+1e-8 and v['resultant_n'] <= 1. and
                np.all(values[loaded] <= .4*self.peaks[k][loaded]+1e-8) and
                np.all(self.peaks[k][loaded]-values[loaded] >= .2-1e-8))
        if not low:
            self.history = []
            return False
        self.history.append(packet)
        if len(self.history) < 5 or packet['sample_finished_monotonic_s']-self.history[0]['sample_finished_monotonic_s'] < .5:
            return False
        reference = {}
        for k in self.peaks:
            points = np.array([force_arrays(p['modules'][k])[0] for p in self.history])
            resultant = np.array([force_arrays(p['modules'][k])[1] for p in self.history])
            if np.ptp(points, axis=0).max() > .1+1e-8 or np.ptp(resultant, axis=0).max() > .1+1e-8:
                self.history = [packet]
                return False
            reference[k] = (np.median(points, axis=0), np.median(resultant, axis=0))
        self.reference = reference
        return True

    def require(self, packet, now):
        checked_packet(packet, now, self.session)
        if self.reference is None:
            raise RuntimeError('尚无机械臂退离证明')
        for k, (points, resultant) in self.reference.items():
            p, r = force_arrays(packet['modules'][k])
            if np.max(np.abs(p-points)) >= .2-1e-8 or np.max(np.abs(r-resultant)) >= .3-1e-8:
                raise RuntimeError('退离后的规划/换位期间出现新增受力')
