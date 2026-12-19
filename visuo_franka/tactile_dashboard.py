#!/usr/bin/env python3
"""Local read-only force dashboard; shares capture frames when probing."""
import argparse
from collections import deque
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time
import uuid

import numpy as np

from sensor_access import sensor_lock
from tactile_binding import validate_binding, logical_modules
from tactile_capture import sample_board
from tactile_core import ContactProcessor, force_arrays, validate_packet
from tactile_diagnostic_capture import SCHEMA as DIAGNOSTIC_SCHEMA, validate_display_packet, module_ids_for_display

WEB = Path(__file__).with_name('web')


def display_sample(packet, baseline=None, allow_missing=False):
    modules = {}
    ids = module_ids_for_display(packet.get('module_ids', [13, 17]))
    binding = packet.get('module_binding', {str(i): i for i in ids})
    for key in (str(i) for i in ids):
        if allow_missing and key not in packet['modules']:
            modules[str(binding[key])] = None
            continue
        points, resultant = force_arrays(packet['modules'][key])
        zero = None if baseline is None else baseline.get(key)
        delta, force_delta = None, None
        if zero is not None:
            p0, r0 = np.asarray(zero['points']), np.asarray(zero['resultant'])
            if p0.shape != (135, 3) or r0.shape != (3,) or not np.isfinite(p0).all() or not np.isfinite(r0).all():
                raise ValueError('空载基线维度或数值无效')
            delta, force_delta = (points-p0).tolist(), (resultant-r0).tolist()
        detection = packet.get('detection', {}).get(key)
        modules[str(binding[key])] = dict(raw_n=points.tolist(), delta_n=delta, resultant_raw_n=resultant.tolist(),
                            resultant_delta_n=force_delta, detection=detection)
    robot = packet.get('robot')
    event = packet.get('stop_event')
    return dict(session_id=packet['session_id'], sequence=packet['sequence'],
                started=packet['sample_started_monotonic_s'], finished=packet['sample_finished_monotonic_s'],
                timestamp_s=packet.get('timestamp_s'), modules=modules, module_ids=sorted(binding.values()),
                width_mm=None if robot is None else robot['width_m']*1000,
                last_contact=None if event is None else dict(reason=event['reason'],
                    sequence=event['tactile']['sequence'], timestamp_s=event['tactile'].get('timestamp_s')))


class Dashboard:
    def __init__(self, results, port='/dev/ttyACM0', follow_only=False, clock=time.monotonic,
                 idle_baseline=None):
        self.results, self.port, self.follow_only, self.clock = Path(results), port, follow_only, clock
        self.lock = threading.Lock()
        self.value = dict(status='waiting', message='等待传感器或采集会话', sample=None,
                          source=None, source_path=None, history=[], session_id=None)
        self.history = deque(maxlen=240)
        self.latest_path, self.scan_at = None, -1.
        self.baseline_key, self.baseline = None, None
        self.raw_session, self.raw_sequence = 'raw-'+uuid.uuid4().hex, 0
        self.board, self.counts = None, None
        self.idle_baseline = idle_baseline
        self.idle_detector = None
        if idle_baseline is not None:
            saved = json.loads(Path(idle_baseline).read_text())
            if saved.get('control_eligible') is False:
                raise ValueError('不能以人工诊断参考作为空载零点')
            self.idle_binding = validate_binding(saved['module_binding'])
            self.idle_hardware = saved['hardware']
            self.idle_detector = ContactProcessor(saved['baseline_raw'], minimum_on_n=.3)

    def find_latest(self):
        if self.clock()-self.scan_at >= 0.8:
            paths = (list(self.results.glob('*/tactile/latest.json')) +
                     list(self.results.glob('*/*/tactile/latest.json')) +
                     list(self.results.glob('*/latest.json')))
            candidates = []
            for path in paths:
                try:
                    candidates.append((path.stat().st_mtime_ns, path))
                except FileNotFoundError:
                    pass
            self.latest_path = max(candidates, key=lambda x:x[0])[1] if candidates else None
            self.scan_at = self.clock()
        return self.latest_path

    def publish(self, sample, source, path=None):
        with self.lock:
            if self.value['session_id'] != sample['session_id']:
                self.history.clear()
            previous = self.value.get('sample')
            if previous is None or (previous['session_id'], previous['sequence']) != (sample['session_id'], sample['sequence']):
                self.history.append(dict(t=sample['finished'], values={key: float(np.linalg.norm(
                    m['resultant_delta_n'] if m['resultant_delta_n'] is not None else m['resultant_raw_n']))
                    for key, m in sample['modules'].items() if m is not None}))
            self.value = dict(status='live', message='正在更新', sample=sample, source=source,
                              source_path=None if path is None else str(path), session_id=sample['session_id'],
                              history=list(self.history))

    def unavailable(self, status, message, path=None):
        with self.lock:
            self.value.update(status=status, message=message,
                              source_path=None if path is None else str(path))

    def poll_once(self):
        path = self.find_latest()
        file_status, file_error = None, None
        if path is not None:
            try:
                packet = json.loads(path.read_text(encoding='utf-8'))
                file_status = packet.get('status')
                if packet.get('schema') == DIAGNOSTIC_SCHEMA:
                    try:
                        validate_display_packet(packet, self.clock(), allow_partial=True)
                        key = (str(path), packet['session_id'])
                        if key != self.baseline_key:
                            base = json.loads(path.with_name('baseline.json').read_text(encoding='utf-8'))
                            if base['session_id'] != packet['session_id']:
                                raise ValueError('诊断帧和比较基线不属于同一会话')
                            self.baseline, self.baseline_key = base['baseline'], key
                        self.publish(display_sample(packet, self.baseline, allow_missing=True), 'diagnostic', path)
                        if packet['module_errors']:
                            self.unavailable('partial' if packet['modules'] else 'error', packet['error'], path)
                    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                        status = file_status if file_status in ('calibrating', 'stopped') else 'error'
                        self.unavailable(status, str(exc), path)
                    return  # Never hide invalid diagnostic data by falling back to serial.
                if file_status == 'ready':
                    validate_packet(packet, now=self.clock())
                    key = (str(path), packet['session_id'])
                    if key != self.baseline_key:
                        base = json.loads(path.with_name('baseline.json').read_text(encoding='utf-8'))
                        if base['session_id'] != packet['session_id']:
                            raise ValueError('触觉帧和空载基线不属于同一会话')
                        self.baseline, self.baseline_key = base['baseline'], key
                    self.publish(display_sample(packet, self.baseline), 'capture', path)
                    return
                file_error = packet.get('error') or {'calibrating':'正在采集空载基线', 'stopped':'采集已停止'}.get(file_status, '采集异常')
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                file_error = str(exc)
        if self.follow_only:
            self.unavailable(file_status if file_status in ('calibrating', 'stopped', 'error') else 'waiting',
                             file_error or '等待夹爪探测或触觉采集启动', path)
            return
        try:
            with sensor_lock(self.port):
                if self.board is None:
                    from visuo.paxini_gen3_high_speed import Gen3HighSpeedBoard
                    board = Gen3HighSpeedBoard(self.port, timeout_s=0.2)
                    meta = board.read_snapshot()
                    counts = {m['index']:m['point_count'] for m in meta['modules']}
                    ids = module_ids_for_display(meta['module_indices'])
                    if counts != {i: 135 for i in ids}:
                        raise ValueError('需要两个实际模块，各135测点')
                    if self.idle_detector is not None and (
                            sorted(self.idle_binding.values()) != sorted(ids) or
                            any(meta[k] != self.idle_hardware[k] for k in ('firmware', 'data_type', 'module_indices'))):
                        raise ValueError('当前触觉硬件与显示零点不符')
                    self.board, self.counts = board, counts
                started, finished, modules = sample_board(self.board, self.counts)
            self.raw_sequence += 1
            packet = dict(session_id=self.raw_session, sequence=self.raw_sequence,
                timestamp_s=time.time(), sample_started_monotonic_s=started,
                sample_finished_monotonic_s=finished, modules=modules, module_ids=sorted(self.counts))
            if self.idle_detector is None:
                self.publish(display_sample(packet), 'sensor')
            else:
                bound = logical_modules(modules, self.idle_binding)
                packet.update(module_ids=[13, 17], module_binding=self.idle_binding,
                              modules=bound, detection=self.idle_detector.process(bound))
                self.publish(display_sample(packet, self.idle_detector.baseline),
                             'sensor_zeroed', self.idle_baseline)
        except RuntimeError as exc:
            self.unavailable('calibrating' if file_status == 'calibrating' else 'waiting',
                             file_error or str(exc), path)
        except Exception as exc:
            self.board, self.counts = None, None
            self.unavailable('error', '读取传感器失败：{}'.format(exc), path)

    def state(self):
        with self.lock:
            value = copy.deepcopy(self.value)
        value['port'] = self.port
        sample = value['sample']
        if sample is not None:
            age = self.clock()-sample['finished']
            value['age_s'] = age
            if value['status'] in ('live', 'partial') and (age > 0.7 or age < -0.05):
                value.update(status='stale', message='数据未更新，当前画面为最后一帧')
            value['sample_duration_s'] = sample['finished']-sample['started']
            history = value['history']
            span = history[-1]['t']-history[0]['t'] if len(history)>1 else 0
            value['hz'] = (len(history)-1)/span if span>0 else None
        return value

    def run(self, stop):
        while not stop.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                self.unavailable('error', str(exc))
            stop.wait(0.06)


def handler(dashboard):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/api/state':
                body = json.dumps(dashboard.state(), ensure_ascii=False, allow_nan=False).encode('utf-8')
                mime = 'application/json; charset=utf-8'
            elif self.path == '/layout.json':
                body = (WEB/'layout.json').read_bytes()
                mime = 'application/json; charset=utf-8'
            elif self.path in ('/', '/dashboard.js'):
                file = 'index.html' if self.path == '/' else 'dashboard.js'
                body = (WEB/file).read_bytes()
                mime = 'text/html; charset=utf-8' if file == 'index.html' else 'text/javascript; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description='真实 GEN3 力点阵网页，只读，不控制机器人或设置零点')
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--http-port', type=int, default=8765)
    parser.add_argument('--idle-baseline', type=Path, help='独立显示使用明确指定的空载基线，采集时仍跟随该次采集')
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1]/'calibration_handoff_20261017/results')
    parser.add_argument('--follow-only', action='store_true', help='仅跟随采集文件，不访问串口')
    args = parser.parse_args()
    if not 1 <= args.http_port <= 65535:
        parser.error('网页端口范围1–65535')
    stop = threading.Event()
    dashboard = Dashboard(args.results, args.port, args.follow_only, idle_baseline=args.idle_baseline)
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.http_port), handler(dashboard))
    except OSError as exc:
        parser.exit(2, '网页启动失败: {}\n'.format(exc))
    worker = threading.Thread(target=dashboard.run, args=(stop,), daemon=True)
    worker.start()
    def terminate(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    print('触觉点阵网页：http://127.0.0.1:{}/ （Ctrl+C停止）'.format(server.server_port), flush=True)
    print('独立显示参考：{}。探测时自动共享采集帧。'.format(args.idle_baseline or '原始读数'), flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()
