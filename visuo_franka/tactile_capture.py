#!/usr/bin/env python3
"""Real GEN3 capture: unloaded baseline, full taxels, contact and optional ROS state."""
import argparse
import json
import math
from pathlib import Path
import signal
import time
import uuid

from tactile_core import ContactLatch, ContactProcessor, atomic_json, force_arrays
from sensor_access import sensor_lock
from tactile_binding import load_binding, logical_modules


def publish_sample(latest, stream, packet):
    """Publish control data before the history write; keep acquisition times."""
    before = time.monotonic()
    atomic_json(latest, dict(packet, published_monotonic_s=before))
    published = time.monotonic()
    stream.write(json.dumps(dict(type='sample', **packet), allow_nan=False)+'\n')
    stream.flush()
    return dict(sequence=packet['sequence'], sample_finished_monotonic_s=packet['sample_finished_monotonic_s'],
                publish_started_monotonic_s=before, publish_finished_monotonic_s=published,
                history_finished_monotonic_s=time.monotonic())


class InvalidForceSample(ValueError):
    def __init__(self, index, module, started, finished, reason):
        super().__init__("GEN3 模块 {}: {}".format(index, reason))
        self.sample = dict(module_id=index, module=module,
                           sample_started_monotonic_s=started,
                           sample_finished_monotonic_s=finished)


def sample_board(board, counts):
    from visuo.paxini_gen3_high_speed import (
        REG_RESULTANT_FORCE_BASE, RESULTANT_FORCE_BYTES,
        REG_DISTRIBUTED_FORCE_BASE, FINGER_MODULE_WINDOW_BYTES,
        DISTRIBUTED_POINT_BYTES, decode_resultant_force, decode_distributed_forces)

    module_ids = sorted(counts)
    if len(module_ids) != 2 or any(type(i) is not int or not 0 <= i < 20 for i in module_ids):
        raise ValueError('需要两个不同的高速板手指模块编号')
    started = time.monotonic()
    modules = {}
    for index in module_ids:
        count = counts[index]
        if type(count) is not int or not 0 < count * DISTRIBUTED_POINT_BYTES <= FINGER_MODULE_WINDOW_BYTES:
            raise ValueError('测点数量超出高速板模块寄存器窗口')
        result_register = REG_RESULTANT_FORCE_BASE + index * RESULTANT_FORCE_BYTES
        points_register = REG_DISTRIBUTED_FORCE_BASE + index * FINGER_MODULE_WINDOW_BYTES
        result_started = time.monotonic()
        result_raw = board.read_register(result_register, RESULTANT_FORCE_BYTES)
        result_finished = time.monotonic()
        points_raw = board.read_register(points_register, count * DISTRIBUTED_POINT_BYTES)
        points_finished = time.monotonic()
        force = decode_resultant_force(result_raw)
        points = decode_distributed_forces(points_raw, count)
        # Preserve the payloads before interpretation; no extra register reads.
        # The GEN4 direct-sensor resultant format and the adapter's historical
        # low-byte decoder differ, so future audits need the complete words.
        module = dict(resultant_force_n=list(force), distributed_force_n=[list(p) for p in points],
            raw_registers=dict(resultant_register=result_register, distributed_register=points_register,
                resultant_payload_hex=result_raw.hex(), distributed_payload_hex=points_raw.hex(),
                resultant_started_monotonic_s=result_started,
                resultant_finished_monotonic_s=result_finished,
                distributed_finished_monotonic_s=points_finished,
                decoder='adapter-legacy-resultant-low-byte-v1-taxel-int8-int8-uint8-0.1'))
        try:
            force_arrays(module)
        except ValueError as exc:
            raise InvalidForceSample(index, module, started, time.monotonic(), str(exc)) from exc
        modules[str(index)] = module
    return started, time.monotonic(), modules


def robot_snapshot(path):
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != "visuo-tactile-robot-v1":
            return None
        now = time.monotonic()
        if any(not 0 <= now - data[key] <= 0.25 for key in ("arm_received_monotonic_s", "gripper_received_monotonic_s")):
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def capture(args):
    # The dashboard relinquishes ownership between samples; a probe keeps it
    # throughout calibration and capture so both consumers use the same frames.
    with sensor_lock(args.port, timeout_s=3):
        return capture_locked(args)


def capture_locked(args):
    from visuo.paxini_gen3_high_speed import Gen3HighSpeedBoard

    if args.output.exists():
        raise ValueError("采集目录已存在，请使用新目录")
    args.output.mkdir(parents=True)
    latest = args.output / "latest.json"
    session = uuid.uuid4().hex
    base = dict(schema="visuo-gen3-live-v1", session_id=session, module_ids=[13, 17])
    atomic_json(latest, dict(base, status="calibrating"))
    try:
        board = Gen3HighSpeedBoard(args.port, baudrate=args.baudrate, timeout_s=0.2)
        metadata = board.read_snapshot()
        binding = load_binding(getattr(args, 'module_map', None), metadata)
        base['module_binding'] = binding
        counts = {i: 135 for i in binding.values()}
        baseline_from = getattr(args, 'baseline_from', None)
        if baseline_from:
            previous = json.loads(baseline_from.read_text(encoding='utf-8'))
            if previous.get('control_eligible') is False:
                raise ValueError('人工诊断参考禁止直接用于正式运动采集，请建立正式空载基线')
            if previous.get('module_binding', {'13': 13, '17': 17}) != binding:
                raise ValueError('空载基线的实际接口对应与当前配置不一致')
            old_hw = previous['hardware']
            keys = ('firmware', 'module_indices', 'data_type')
            if any(old_hw[k] != metadata[k] for k in keys):
                raise ValueError('已有空载基线的硬件信息与当前不符')
            old_counts = {m['index']: m['point_count'] for m in old_hw['modules']}
            if old_counts != {m['index']: m['point_count'] for m in metadata['modules']}:
                raise ValueError('已有空载基线的测点数量与当前不符')
            frames = previous['baseline_raw']
            print('沿用已保存空载基线，不对当前接触状态归零：{}'.format(baseline_from), flush=True)
        else:
            print("已识别 GEN3 {}；保持两侧触面空载，采集 {} 帧零点。".format(metadata["firmware"], args.baseline_frames), flush=True)
            frames = []
            for _ in range(args.baseline_frames):
                _, _, physical = sample_board(board, counts)
                frame = logical_modules(physical, binding)
                frames.append(frame)
                time.sleep(args.interval)
        detector = ContactProcessor(frames, minimum_on_n=args.contact_on_n)
        atomic_json(args.output / "baseline.json", dict(base, baseline=detector.baseline,
                                                       hardware=metadata, baseline_raw=frames,
                                                       baseline_reused_from=str(baseline_from) if baseline_from else None,
                                                       force_unit='adapter_decoded_nominal_n', force_unit_calibrated=False))
        print('逻辑触面→实际板接口：{}；保留真实寄存器地址及接口编号。'.format(binding), flush=True)
        print("空载基线就绪。接触阈值: {} N；仅采集，不发送运动指令。".format(
            {k: round(v["on_n"], 3) for k, v in detector.baseline.items()}), flush=True)
        sequence, latch = 0, ContactLatch()
        patch_safety_event = None
        pressure_latch = None
        if getattr(args, 'press_to_force', False) or getattr(args, 'bilateral_contact', False):
            from close_patch_policy import PressureTargetLatch
            pressure_latch = PressureTargetLatch(bilateral=getattr(args, 'bilateral_pressure', False),
                                                contact=getattr(args, 'bilateral_contact', False))
        with (args.output / "samples.jsonl").open("x", encoding="utf-8") as stream, \
                (args.output / 'transport_timing.jsonl').open('x', encoding='utf-8') as timing:
            stream.write(json.dumps(dict(type="metadata", **base, firmware=metadata["firmware"])) + "\n")
            stream.flush()
            last_print = 0.0
            while True:
                started, finished, physical = sample_board(board, counts)
                modules = logical_modules(physical, binding)
                sequence += 1
                packet = dict(base, status="ready", sequence=sequence, timestamp_s=time.time(),
                              sample_started_monotonic_s=started, sample_finished_monotonic_s=finished,
                              modules=modules, detection=detector.process(modules),
                              robot=robot_snapshot(args.robot_state))
                if getattr(args, 'patch_safety', False):
                    from close_patch_policy import force_reason, safety_config
                    reason = force_reason(packet)
                    if patch_safety_event is None and reason:
                        patch_safety_event = dict(reason=reason, sequence=sequence,
                                                  timestamp_s=packet['timestamp_s'],
                                                  modules=modules, detection=packet['detection'])
                    packet.update(patch_safety_enabled=True, patch_safety_event=patch_safety_event,
                                  patch_safety_limits=safety_config())
                if pressure_latch is not None:
                    packet = pressure_latch.update(packet)
                packet = latch.update(packet)
                transport = publish_sample(latest, stream, packet)
                timing.write(json.dumps(transport)+'\n')
                timing.flush()
                if finished - last_print >= 1:
                    print("帧 {} | ".format(sequence) + " | ".join(
                        "{}:变化 {:.2f}N 接触 {} 激活点 {}".format(k, v["signal_n"], int(v["contact"]), len(v["active_taxel_indices"]))
                        for k, v in packet["detection"].items()), flush=True)
                    last_print = finished
                time.sleep(args.interval)
    except BaseException as exc:
        if isinstance(exc, InvalidForceSample):
            atomic_json(args.output / "invalid_sample.json", dict(base, status="error", error=str(exc),
                                                                 timestamp_s=time.time(), **exc.sample))
        atomic_json(latest, dict(base, status="stopped" if isinstance(exc, KeyboardInterrupt) else "error",
                                 error=str(exc), timestamp_s=time.time()))
        raise


def main():
    parser = argparse.ArgumentParser(description="真实 GEN3 连续采集，只读取传感器，不控制夹爪")
    parser.add_argument("--port", required=True, help="例如 /dev/serial/by-id/… 或 /dev/ttyUSB0")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-state", type=Path, help="gripper_probe.py 写出的共享 robot_latest.json")
    parser.add_argument("--baseline-frames", type=int, default=20)
    parser.add_argument("--baseline-from", type=Path, help="明确沿用同一硬件与安装条件下的空载 baseline.json；当前已接触时禁止重新归零")
    parser.add_argument('--module-map', type=Path, help='已独立核对物理侧的接口映射文件；不自动把新接口当成旧安装侧')
    parser.add_argument("--contact-on-n", type=float, default=0.2)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument('--patch-safety', action='store_true', help='闭合采点模式：独立锁存过载，力限由close_patch_policy统一定义')
    parser.add_argument('--press-to-force', action='store_true',
                        help='锁存单点法向变化达到1.0的事件；使用现有解码单位，需配合--patch-safety')
    parser.add_argument('--bilateral-pressure', action='store_true',
                        help='锁存同帧双侧峰值均达到1.1的事件，并独立锁存单侧1.2上限；需--press-to-force')
    parser.add_argument('--bilateral-contact', action='store_true',
                        help='锁存同帧双侧有效点和连续3帧确认；独立锁存单侧上限')
    args = parser.parse_args()
    if args.baseline_frames < 5 or not math.isfinite(args.interval) or not 0 <= args.interval <= 0.1:
        parser.error("零点至少 5 帧，interval 在 0 到 0.1 秒")
    if not math.isfinite(args.contact_on_n) or args.contact_on_n <= 0:
        parser.error("接触阈值必须是正有限数")
    if (args.press_to_force or args.bilateral_contact) and (not args.patch_safety or args.contact_on_n < .3):
        parser.error('加压或双侧接触模式需要--patch-safety且--contact-on-n至少0.3')
    if args.bilateral_pressure and not args.press_to_force:
        parser.error('--bilateral-pressure需要--press-to-force')
    if args.bilateral_contact and args.press_to_force:
        parser.error('--bilateral-contact与--press-to-force不能同时使用')
    def terminate(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    try:
        capture(args)
    except KeyboardInterrupt:
        print("采集结束，已有数据已保存。")
    except Exception as exc:
        parser.exit(2, "触觉采集失败: {}\n".format(exc))


if __name__ == "__main__":
    main()
