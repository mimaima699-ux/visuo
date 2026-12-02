"""Cooperative cross-process ownership for the GEN3 serial reader."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import time


@contextmanager
def sensor_lock(port, timeout_s=0):
    key = hashlib.sha256(os.path.realpath(str(port)).encode()).hexdigest()[:20]
    path = Path('/tmp') / 'visuo-gen3-{}-{}.lock'.format(os.getuid(), key)
    deadline = time.monotonic()+timeout_s
    with path.open('a') as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('GEN3 串口正在被其他采集进程使用')
                time.sleep(0.02)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
