#!/usr/bin/env python3
"""Read-only manual diagnostics. These packets can never authorize motion."""
import argparse
import json
from pathlib import Path
import signal
import time
import uuid

import numpy as np

from sensor_access import sensor_lock
from tactile_core import ContactProcessor, atomic_json, force_arrays

SCHEMA = 'paxini-manual-diagnostic-v1'


def module_ids_for_display(ids):
    if (not isinstance(ids, (list, tuple)) or len(ids) != 2 or
            any(type(i) is not int or not 0 <= i < 20 for i in ids) or
            list(ids) != sorted(set(ids))):
        raise ValueError('需要两个升序、不重复的手指模块编号（0–19）')
    return tuple(ids)


def read_module(board, index):
    from visuo.paxini_gen3_high_speed import (
        REG_RESULTANT_FORCE_BASE, REG_DISTRIBUTED_FORCE_BASE,
        decode_resultant_force, decode_distributed_forces)
    started = time.monotonic()
    raw = {}
    try:
        for label, register, length in (
                ('resultant', REG_RESULTANT_FORCE_BASE+index*6, 6),
                ('distributed', REG_DISTRIBUTED_FORCE_BASE+index*512, 405)):
            response, frame = board._read_frame(register, length)
            raw[label] = dict(register=register, payload_hex=response.data.hex(),
                              validated_frame_hex=frame.hex())
        module = dict(resultant_force_n=list(decode_resultant_force(
            bytes.fromhex(raw['resultant']['payload_hex']))),
            distributed_force_n=[list(p) for p in decode_distributed_forces(
                bytes.fromhex(raw['distributed']['payload_hex']), 135)])
        force_arrays(module)
        return dict(valid=True, module=module, raw_registers=raw,
                    started=started, finished=time.monotonic())
    except (OSError, ValueError, TimeoutError) as exc:
        return dict(valid=False, error=str(exc), raw_registers=raw,
                    started=started, finished=time.monotonic())


def describe(module, zero):
    points, resultant = force_arrays(module)
    delta = points-np.asarray(zero['points'])
    rd = resultant-np.asarray(zero['resultant'])
    active = np.flatnonzero(delta[:, 2] >= np.asarray(zero['taxel_on_n'])-1e-8)
    value = float(max(np.abs(delta).max(), np.abs(rd).max()))
    return dict(contact=bool(value >= zero['on_n']-1e-8), signal_n=value,
                on_threshold_n=zero['on_n'], resultant_delta_n=rd.tolist(),
                positive_normal_sum_n=float(np.maximum(delta[:, 2], 0).sum()),
                positive_normal_delta_n=np.maximum(delta[:, 2], 0).tolist(),
                active_taxel_indices=active.tolist())


def read_packet(board, baseline, session_id, sequence):
    ids = module_ids_for_display(sorted(int(k) for k in baseline))
    started = time.monotonic()
    # A failed module never suppresses the other module's real read.
    reads = {str(i): read_module(board, i) for i in ids}
    modules = {k: v['module'] for k, v in reads.items() if v['valid']}
    errors = {k: v['error'] for k, v in reads.items() if not v['valid']}
    return dict(schema=SCHEMA, control_eligible=False, mode='read_only_manual_diagnostic',
                type='diagnostic_sample', session_id=session_id, sequence=sequence,
                module_ids=list(ids),
                status='error' if errors else 'ready', timestamp_s=time.time(),
                sample_started_monotonic_s=started, sample_finished_monotonic_s=time.monotonic(),
                modules=modules, module_errors=errors, module_reads=reads,
                detection={k: describe(v, baseline[k]) for k, v in modules.items()},
                error='；'.join('模块'+k+': '+v for k, v in errors.items()) if errors else None,
                robot_commanded=False, hardware_zero_commanded=False)


def validate_display_packet(packet, now, allow_partial=False):
    """Require a complete, fresh diagnostic frame for display, never control."""
    if packet.get('schema') != SCHEMA or packet.get('control_eligible') is not False:
        raise ValueError('需要明确禁止控制的诊断帧')
    if packet.get('status') not in ('ready', 'error'):
        raise ValueError(packet.get('error') or '诊断记录未就绪')
    modules, errors = packet.get('modules', {}), packet.get('module_errors', {})
    expected = {str(i) for i in module_ids_for_display(packet.get('module_ids', [13, 17]))}
    if (set(modules) & set(errors) or set(modules) | set(errors) != expected or
            (packet['status'] == 'ready') != (not errors)):
        raise ValueError('诊断帧的有效及无效模块不一致')
    if errors and not allow_partial:
        raise ValueError(packet.get('error') or '诊断帧存在无效模块')
    start, finish = packet['sample_started_monotonic_s'], packet['sample_finished_monotonic_s']
    if not np.isfinite([start, finish, now]).all() or not 0 <= finish-start <= .3 or not -.05 <= now-finish <= .35:
        raise ValueError('诊断数据过期或采样超时')
    for module in packet['modules'].values():
        force_arrays(module)


def main():
    parser = argparse.ArgumentParser(description='仅人工触觉诊断：按模块保留无效帧并继续记录，数据禁止控制机器人')
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--baseline-from', type=Path)
    parser.add_argument('--unloaded', action='store_true', help='两侧已确认空载时采集新的软件基线，不执行硬件归零')
    parser.add_argument('--baseline-frames', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--duration', type=float, default=900.)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or not 1 <= args.duration <= 1800:
        parser.error('诊断时间范围1–1800秒')
    if bool(args.baseline_from) == args.unloaded:
        parser.error('指定--baseline-from作比较，或在确认空载后指定--unloaded采新基线，二选一')
    if not 5 <= args.baseline_frames <= 300:
        parser.error('基线帧数范围5–300')
    from visuo.paxini_gen3_high_speed import Gen3HighSpeedBoard
    args.output.mkdir(parents=True, exist_ok=False)
    session = uuid.uuid4().hex
    latest = args.output/'latest.json'
    stop = False
    def terminate(signum, frame):
        nonlocal stop
        stop = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, terminate)
    summary = dict(schema=SCHEMA, control_eligible=False, session_id=session,
                   baseline_reused_from=str(args.baseline_from.resolve()) if args.baseline_from else None,
                   baseline_is_comparison_only=True, robot_commanded=False,
                   hardware_zero_commanded=False, valid_frames=0, partial_frames=0)
    atomic_json(latest, dict(schema=SCHEMA, control_eligible=False, session_id=session,
                            status='calibrating', error='正在识别模块并读取空载基线'))
    try:
        with sensor_lock(args.port, timeout_s=3):
            board = Gen3HighSpeedBoard(args.port, timeout_s=.2)
            meta = board.read_snapshot()
            counts = {m['index']: m['point_count'] for m in meta['modules']}
            ids = module_ids_for_display(meta['module_indices'])
            if counts != {i: 135 for i in ids}:
                raise ValueError('需要两块模块各135点')
            summary['hardware'] = meta
            summary['module_invalid_counts'] = {str(i): 0 for i in ids}
            if args.baseline_from:
                previous = json.loads(args.baseline_from.read_text())
                baseline = previous['baseline']
                if set(baseline) != {str(i) for i in ids}:
                    raise ValueError('比较基线的模块编号与当前接口不一致，不能套用旧接口零点')
                frames = previous.get('baseline_raw')
            else:
                print('实际模块{}，保持两侧空载，采集{}帧软件基线。'.format(list(ids), args.baseline_frames), flush=True)
                frames = []
                for _ in range(args.baseline_frames):
                    reads = {str(i): read_module(board, i) for i in ids}
                    if any(not item['valid'] for item in reads.values()):
                        atomic_json(args.output/'invalid_baseline.json', reads)
                        raise ValueError('基线采样存在无效数据，未建立零点')
                    frames.append({key: item['module'] for key, item in reads.items()})
                    time.sleep(.04)
                baseline = ContactProcessor(frames, module_ids=ids, minimum_on_n=.3, taxel_on_n=.3).baseline
            atomic_json(args.output/'baseline.json', dict(session_id=session, baseline=baseline,
                        baseline_raw=frames, hardware=meta, module_ids=list(ids),
                        schema=SCHEMA, control_eligible=False, source=summary['baseline_reused_from'],
                        unloaded_confirmed=args.unloaded,
                        force_unit='adapter_decoded_nominal_n', force_unit_calibrated=False))
            print('基线就绪；模块{}，仅记录和显示，不发送机器人命令。'.format(list(ids)), flush=True)
            atomic_json(args.output/'session.json', summary)
            deadline, sequence, last_print = time.monotonic()+args.duration, 0, 0.
            with (args.output/'diagnostic_samples.jsonl').open('x') as stream:
                while not stop and time.monotonic() < deadline:
                    sequence += 1
                    packet = read_packet(board, baseline, session, sequence)
                    atomic_json(latest, packet)
                    stream.write(json.dumps(packet, separators=(',', ':'))+'\n')
                    stream.flush()
                    summary['partial_frames' if packet['module_errors'] else 'valid_frames'] += 1
                    for key in packet['module_errors']:
                        summary['module_invalid_counts'][key] += 1
                    if time.monotonic()-last_print > 2:
                        print('诊断帧 {}，有效模块 {}，无效模块 {}；禁止用于运动'.format(
                            sequence, list(packet['modules']), list(packet['module_errors'])), flush=True)
                        last_print = time.monotonic()
                    time.sleep(.04)
    except Exception as exc:
        summary['error'] = str(exc)
        raise
    finally:
        atomic_json(latest, dict(schema=SCHEMA, control_eligible=False, session_id=session,
                                status='error' if summary.get('error') else 'stopped',
                                error=summary.get('error') or '人工诊断记录已停止', timestamp_s=time.time()))
        atomic_json(args.output/'summary.json', summary)


if __name__ == '__main__':
    main()
