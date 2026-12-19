"""Bounded background recording; disk I/O never runs in the arm control loop."""
import json
import math
from pathlib import Path
import queue
import threading
import time

from tactile_core import atomic_json


class RecordingError(RuntimeError):
    pass


class QueuedRecorder:
    """Record immutable observations, and fail closed on writer faults/backlog.

    Callers must not mutate queued observations. Drain only after segment()
    has stopped the controller, including when segment() raises an exception.
    """
    def __init__(self, path, robot_state=None, max_pending=64, close_timeout_s=3.):
        if (type(max_pending) is not int or max_pending <= 0 or
                not math.isfinite(close_timeout_s) or close_timeout_s <= 0):
            raise ValueError('记录队列容量和排空时间必须为正且有限')
        self.path = Path(path)
        self.robot_state = robot_state
        self.pending = queue.Queue(maxsize=max_pending)
        self.close_timeout_s = close_timeout_s
        self.error = None
        self.closed = False
        self.ready = threading.Event()
        self.worker = threading.Thread(target=self._write, daemon=True)

    def _write_row(self, stream, row):
        row['write_started_monotonic_s'] = time.monotonic()
        stream.write(json.dumps(row, allow_nan=False)+'\n')
        stream.flush()
        if self.robot_state is not None and 'robot' in row:
            atomic_json(self.robot_state, row['robot'])

    def _write(self):
        try:
            with self.path.open('a') as stream:
                self.ready.set()
                while True:
                    row = self.pending.get()
                    if row is None:
                        return
                    self._write_row(stream, row)
        except BaseException as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.ready.set()

    def check(self):
        if self.error is not None:
            raise RecordingError('控制记录写入失败：'+self.error)
        if self.closed or not self.worker.is_alive():
            raise RecordingError('控制记录线程已停止')

    def __call__(self, kind, **extra):
        self.check()
        try:
            self.pending.put_nowait(dict(type=kind, queued_monotonic_s=time.monotonic(), **extra))
        except queue.Full:
            raise RecordingError('控制记录队列已满；停止动作，不丢弃观测继续运行')

    def __enter__(self):
        self.worker.start()
        if not self.ready.wait(timeout=self.close_timeout_s):
            raise RecordingError('控制记录文件打开超时；未启动运动')
        self.check()
        return self

    def close(self):
        if self.closed:
            return
        self.closed = True
        deadline = time.monotonic()+self.close_timeout_s
        while self.worker.is_alive():
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise RecordingError('控制器停止后记录排空超时')
            try:
                self.pending.put(None, timeout=min(.05, remaining))
                break
            except queue.Full:
                continue
        self.worker.join(timeout=max(0., deadline-time.monotonic()))
        if self.worker.is_alive():
            raise RecordingError('控制器停止后记录排空超时')
        if self.error is not None:
            raise RecordingError('控制记录写入失败：'+self.error)

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except RecordingError as error:
            if exc is None:
                raise
            # Keep the original motion fault and its stop confirmation.
            exc.recording_error = str(error)
