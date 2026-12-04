"""Bounded arm-press policy; no ROS side effects and no guessed module direction."""
import math
import numpy as np

from tactile_core import validate_packet
from trajectory import transform


def closing_axis(robot):
    flange = transform(robot['O_T_EE']) @ np.linalg.inv(transform(robot['F_T_EE']))
    angle = -math.pi/4
    hand_rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                              [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    return flange[:3, :3] @ hand_rotation[:, 1]


def sensor_decision(packet, now):
    validate_packet(packet, now=now)
    event = packet.get('stop_event')
    if event is not None and event['reason'].startswith(('force_limit_', 'normal_sum_limit_', 'overload')):
        return 'overload', []
    for k in ('13', '17'):
        detection = packet['detection'][k]
        r = np.asarray(detection['resultant_delta_n'], dtype=float)
        normals = np.asarray(detection['positive_normal_delta_n'], dtype=float)
        if r.shape != (3,) or normals.shape != (135,) or not np.isfinite(r).all() or not np.isfinite(normals).all():
            raise ValueError('触觉检测量无效')
        if np.max(np.abs(r)) >= 2 or normals.sum() >= 4 or normals.max() >= 1:
            return 'overload', []
    modules = [k for k in ('13', '17') if packet['detection'][k]['contact'] and
               packet['detection'][k]['active_taxel_indices']]
    return ('sample' if modules else 'advance'), modules


class PressCycle:
    """Probe +handY then -handY, unloading to measured start between probes."""
    def __init__(self, start, max_press_m=.003, speed_m_s=.0005):
        if not 0 < max_press_m <= .003 or not 0 < speed_m_s <= .0005:
            raise ValueError('试压最多3mm、速度最多0.5mm/s')
        self.start = transform(start).copy()
        self.limit, self.speed = max_press_m, speed_m_s
        self.phase, self.sign, self.distance = 'press', 1, 0.
        self.hold_time, self.no_contact = 0., []

    def step(self, dt, response, measured_offset):
        if not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError('主循环周期超限')
        if not math.isfinite(measured_offset):
            raise ValueError('实测位移无效')
        capture = False
        if response == 'overload':
            raise RuntimeError('触觉超限，停止试压')
        if self.phase == 'press':
            if response == 'sample':
                self.phase, self.hold_time = 'sample', 0.
            elif self.distance >= self.limit:
                self.no_contact.append(self.sign)
                self.phase = 'return'
            else:
                self.distance = min(self.limit, self.distance+self.speed*dt)
        if self.phase == 'sample':
            capture = response == 'sample'
            self.hold_time += dt
            if self.hold_time >= .7:
                self.phase = 'return'
        if self.phase == 'return':
            self.distance = max(0., self.distance-self.speed*dt)
            if self.distance == 0 and abs(measured_offset) < .0003:
                self.phase, self.hold_time = 'settle', 0.
        elif self.phase == 'settle':
            self.hold_time += dt
            if self.hold_time >= 1.0:
                if self.sign == 1:
                    self.sign, self.phase = -1, 'press'
                else:
                    self.phase = 'done'
        return self.sign*self.distance, capture
