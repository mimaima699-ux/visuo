"""Shared, Python 3.8 compatible contact detection and file transport."""
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def force_arrays(module, point_count=135):
    points = np.asarray(module["distributed_force_n"], dtype=float)
    resultant = np.asarray(module["resultant_force_n"], dtype=float)
    if points.shape != (point_count, 3) or resultant.shape != (3,):
        raise ValueError("GEN3 数据维度与真实测点数量不一致")
    if not np.isfinite(points).all() or not np.isfinite(resultant).all():
        raise ValueError("GEN3 力数据包含非有限数值")
    if np.any(points[:, 2] >= 25.5) or resultant[2] >= 25.5:
        raise ValueError("GEN3 Fz 饱和或无效，拒绝继续夹紧")
    return points, resultant


class ContactProcessor:
    def __init__(self, baseline_frames, module_ids=(13, 17), minimum_on_n=0.2,
                 noise_margin_n=0.1, taxel_on_n=0.2):
        if len(baseline_frames) < 5:
            raise ValueError("空载零点至少需要 5 帧")
        if len(module_ids) != 2 or len(set(module_ids)) != 2 or any(type(i) is not int or not 0 <= i < 20 for i in module_ids):
            raise ValueError("需要两个不同的 GEN3 手指模块编号")
        if any(not math.isfinite(x) or x <= 0 for x in (minimum_on_n, noise_margin_n, taxel_on_n)):
            raise ValueError("触觉阈值必须为正有限数")
        self.module_ids = tuple(module_ids)
        self.baseline = {}
        for index in self.module_ids:
            key = str(index)
            parsed = [force_arrays(frame[key]) for frame in baseline_frames]
            points = np.stack([p for p, _ in parsed])
            resultants = np.stack([r for _, r in parsed])
            p0, r0 = np.median(points, axis=0), np.median(resultants, axis=0)
            p_noise = np.max(np.abs(points - p0), axis=0)
            r_noise = np.max(np.abs(resultants - r0), axis=0)
            on = max(minimum_on_n, float(max(p_noise.max(), r_noise.max())) + noise_margin_n)
            self.baseline[key] = dict(points=p0.tolist(), resultant=r0.tolist(), on_n=on,
                                      taxel_on_n=np.maximum(taxel_on_n, p_noise[:, 2] + noise_margin_n).tolist())

    def process(self, modules):
        result = {}
        for index in self.module_ids:
            key = str(index)
            p, r = force_arrays(modules[key])
            zero = self.baseline[key]
            delta = p - np.asarray(zero["points"])
            resultant_delta = r - np.asarray(zero["resultant"])
            signal = float(max(np.max(np.abs(delta)), np.max(np.abs(resultant_delta))))
            # First threshold crossing stops motion; no multi-frame delay on closing.
            active = np.flatnonzero(delta[:, 2] >= np.asarray(zero["taxel_on_n"]) - 1e-8)
            result[key] = dict(
                contact=bool(signal >= zero["on_n"] - 1e-8), signal_n=signal,
                on_threshold_n=zero["on_n"], resultant_delta_n=resultant_delta.tolist(),
                positive_normal_sum_n=float(np.maximum(delta[:, 2], 0).sum()),
                active_taxel_indices=active.tolist(),
                positive_normal_delta_n=np.maximum(delta[:, 2], 0).tolist())
        return result


class ContactLatch:
    """Keep the first stopping sample of a pulse even after the pulse clears."""
    def __init__(self):
        self.event = None
        self.active = False

    def update(self, packet):
        reason = contact_reason(packet)
        if reason and not self.active:
            # packet does not yet contain stop_event; no recursive sample history.
            self.event = dict(reason=reason, tactile=dict(packet))
        self.active = bool(reason)
        return dict(packet, stop_event=self.event)


class TactileTimingError(RuntimeError):
    def __init__(self, message, **diagnostic):
        super().__init__(message + ": " + json.dumps(diagnostic, ensure_ascii=False))
        self.diagnostic = diagnostic


def validate_packet(packet, now=None, max_age=0.35, expected_session=None):
    if packet.get("schema") != "visuo-gen3-live-v1" or packet.get("status") != "ready":
        raise RuntimeError("触觉采集未就绪或已报错")
    if expected_session is not None and packet.get("session_id") != expected_session:
        raise RuntimeError("触觉采集会话改变，必须重新预检")
    if not isinstance(packet.get("session_id"), str) or not packet["session_id"]:
        raise RuntimeError("触觉会话编号无效")
    if type(packet.get("sequence")) is not int or packet["sequence"] < 1:
        raise RuntimeError("触觉序号无效")
    if packet.get("module_ids") != [13, 17]:
        raise RuntimeError("当前控制配置要求 GEN3 模块顺序 [13,17]")
    now = time.monotonic() if now is None else now
    for field in ("sample_started_monotonic_s", "sample_finished_monotonic_s"):
        stamp = packet[field]
        if type(stamp) not in (float, int) or not math.isfinite(stamp):
            raise RuntimeError("触觉采样时间不是有限数值")
    started, finished = packet["sample_started_monotonic_s"], packet["sample_finished_monotonic_s"]
    if finished < started:
        raise RuntimeError("触觉采样时间无效")
    # A completed GEN3 frame spans ~0.21 s. Bound acquisition duration and
    # completion age separately instead of charging that duration twice.
    duration = finished - started
    if duration > 0.3 or (max_age is not None and not -0.05 <= now-finished <= max_age):
        raise TactileTimingError("触觉采样耗时或完成后数据年龄超限",
                                 sequence=packet["sequence"], sample_duration_s=duration,
                                 sample_start_age_s=now-started, sample_finish_age_s=now-finished,
                                 max_sample_duration_s=0.3, max_finish_age_s=max_age)
    expected = {"13", "17"}
    if set(packet.get("modules", {})) != expected or set(packet.get("detection", {})) != expected:
        raise RuntimeError("触觉模块数据不完整")
    binding = packet.get('module_binding')
    if binding is not None:
        from tactile_binding import validate_binding
        try:
            validate_binding(binding)
            if any(type(packet['modules'][key].get('source_module_id')) is not int or
                   packet['modules'][key]['source_module_id'] != binding[key] for key in expected):
                raise ValueError('实际数据源接口与逻辑侧映射不符')
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
    for key in expected:
        force_arrays(packet["modules"][key])
        item = packet["detection"][key]
        if type(item.get("contact")) is not bool:
            raise RuntimeError("触觉接触状态无效")
        for field in ("signal_n", "on_threshold_n", "positive_normal_sum_n"):
            value = item[field]
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise RuntimeError("触觉判据无效")
        r = np.asarray(item["resultant_delta_n"], dtype=float)
        if r.shape != (3,) or not np.isfinite(r).all():
            raise RuntimeError("触觉合力变化无效")
        indices = item["active_taxel_indices"]
        if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < 135 for i in indices):
            raise RuntimeError("触觉激活点编号无效")
    return packet


def read_tactile(path, now=None, max_age=0.35, expected_session=None):
    with Path(path).open(encoding="utf-8") as stream:
        packet = json.load(stream)
    validate_packet(packet, now, max_age, expected_session)
    if "stop_event" not in packet:
        raise RuntimeError("采集器缺少接触事件锁存，请更新采集程序")
    event = packet["stop_event"]
    if event is not None:
        saved = validate_packet(event["tactile"], now, None, packet["session_id"])
        if (saved["sequence"] > packet["sequence"] or contact_reason(saved) != event["reason"] or
                not event["reason"] or saved.get('module_binding') != packet.get('module_binding')):
            raise RuntimeError("锁存接触事件无效")
    return packet


def contact_reason(packet, max_resultant_n=3.0, max_normal_sum_n=6.0):
    for key, item in packet["detection"].items():
        if np.linalg.norm(item["resultant_delta_n"]) >= max_resultant_n:
            return "force_limit_module_" + key
        if item["positive_normal_sum_n"] >= max_normal_sum_n:
            return "normal_sum_limit_module_" + key
    active = [key for key, item in packet["detection"].items() if item["contact"]]
    return "contact_modules_" + "_".join(active) if active else None
