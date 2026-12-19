"""Frozen, unloaded joint-torque reference for a bounded Cartesian hold.

This never changes the tactile zero, robot payload, or a reference under load.
"""
import time
import uuid

import numpy as np

from fixed_aperture_policy import require_fixed_hand
from tactile_scan_policy import require_unloaded
from trajectory import transform


def checked_reference(reference):
    if (reference.get('schema') != 'tactile-static-hold-v1' or
            reference.get('unloaded') is not True or reference.get('sample_count', 0) < 20 or
            not .6 <= reference.get('span_s', -1) <= 3. or not reference.get('reference_id') or
            not reference.get('session_id') or not np.isfinite(reference.get('captured_monotonic_s', np.nan))):
        raise ValueError('静态保持参考缺少空载/静止采样证据')
    for key, size in [('q_rad', 7), ('measured_torque_nm', 7), ('torque_mad_nm', 7),
                      ('torque_span_80_nm', 7),
                      ('F_x_Ctotal_m', 3)]:
        a = np.asarray(reference[key], dtype=float)
        if a.shape != (size,) or not np.isfinite(a).all():
            raise ValueError('静态保持参考数值无效：'+key)
    if (np.min(reference['torque_mad_nm']) < 0 or np.max(reference['torque_mad_nm']) > .15 or
            np.min(reference['torque_span_80_nm']) < 0 or np.max(reference['torque_span_80_nm']) > .5 or
            not 0 <= reference.get('q_range_rad', -1) <= .0002):
        raise ValueError('静态保持参考不稳定')
    masses = np.array([reference[k] for k in ['m_ee_kg', 'm_load_kg', 'm_total_kg']])
    if (not np.isfinite(masses).all() or np.any(masses < 0) or
            abs(masses[0]+masses[1]-masses[2]) > 1e-5):
        raise ValueError('静态保持参考负载模型无效')
    return reference


def capture_reference(read_state, read_packet, origin, shutdown, require_idle,
                      clock=time.monotonic, pause=time.sleep):
    """Collect only BEFORE the first motion controller starts, once per run."""
    require_idle()
    began = clock()
    rows, stamps, last_packet, last_packet_at = [], [], None, clock()
    session = None
    while not shutdown() and clock()-began < 3.:
        state, packet = read_state(), read_packet()
        session = packet['session_id'] if session is None else session
        require_unloaded(packet, clock(), session)
        if last_packet is not None and packet['sequence'] < last_packet:
            raise RuntimeError('静态保持采样期间触觉序号倒退')
        if packet['sequence'] != last_packet:
            last_packet, last_packet_at = packet['sequence'], clock()
        if clock()-last_packet_at > .5:
            raise RuntimeError('静态保持采样期间触觉未更新')
        pose = require_fixed_hand(state, origin)
        if (np.linalg.norm(pose[:3, 3]-transform(origin['O_T_EE'])[:3, 3]) > .00015 or
                np.max(np.abs(state['dq_rad_s'])) > .01):
            raise RuntimeError('静态保持采样时机器人未静止')
        stamp = state['arm_received_monotonic_s']
        if not 0 <= clock()-stamp <= .25:
            raise RuntimeError('静态保持参考机器人反馈过期')
        holding = state.get('hold_state')
        if holding is None:
            raise RuntimeError('ROS状态缺少静态保持所需的实测力矩/负载字段；未启动运动')
        if not stamps or stamp > stamps[-1]:
            torque = np.asarray(holding['measured_torque_nm'], dtype=float)
            if torque.shape != (7,) or not np.isfinite(torque).all():
                raise RuntimeError('静态保持采样力矩无效')
            q = np.asarray(state['q_rad'], dtype=float)
            model = {k: holding[k] for k in ('m_ee_kg', 'm_load_kg', 'm_total_kg', 'F_x_Ctotal_m')}
            if rows and model != rows[0][2]:
                raise RuntimeError('采样期间机器人负载配置改变')
            rows.append((q, torque, model)); stamps.append(stamp)
            q_range = float(np.ptp(np.stack([r[0] for r in rows]), axis=0).max())
            if q_range > .0002:
                raise RuntimeError('静态保持参考关节位置不稳定')
            if len(rows) >= 20 and stamps[-1]-stamps[0] >= .6:
                require_idle()
                torques = np.stack([r[1] for r in rows])
                median = np.median(torques, axis=0)
                return checked_reference(dict(schema='tactile-static-hold-v1',
                    reference_id=uuid.uuid4().hex, unloaded=True, session_id=session,
                    sample_count=len(rows), span_s=stamps[-1]-stamps[0],
                    captured_monotonic_s=stamps[-1], q_range_rad=q_range,
                    q_rad=np.median(np.stack([r[0] for r in rows]), axis=0).tolist(),
                    measured_torque_nm=median.tolist(),
                    torque_mad_nm=np.median(np.abs(torques-median), axis=0).tolist(),
                    torque_span_80_nm=(np.percentile(torques,90,axis=0)-
                                       np.percentile(torques,10,axis=0)).tolist(), **model))
        elif stamp < stamps[-1]:
            raise RuntimeError('静态保持采样机器人时刻倒退')
        pause(.01)
    raise RuntimeError('3秒内未取得至少20帧/0.6秒静止空载力矩参考；未启动运动')
