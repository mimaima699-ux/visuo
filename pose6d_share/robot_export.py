"""Dependency-free, atomic visual observations for the local robot adapter."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


class RobotPoseWriter:
    def __init__(self, output, cad_path):
        self.output = Path(output)
        self.session = uuid.uuid4().hex
        self.sequence = 0
        self.cad_sha256 = hashlib.sha256(Path(cad_path).read_bytes()).hexdigest()

    def publish(self, status, records=(), started=None, camera_serial=None, error=None):
        now = time.monotonic()
        self.sequence += 1
        instances = []
        for record in records:
            pose = record['pose']
            item = dict(track_id=int(record['track_id']), confidence=record['confidence'],
                        valid=pose is not None, bbox_xyxy=record['bbox_xyxy'])
            if pose is not None:
                item.update(T_camera_object=pose.transform.tolist(), fitness=float(pose.fitness),
                            rmse_m=float(pose.rmse))
            instances.append(item)
        packet = dict(schema='visuo-visual-live-v1', status=status, session_id=self.session,
                      sequence=self.sequence, timestamp_s=time.time(),
                      observation_started_monotonic_s=now if started is None else started,
                      inference_finished_monotonic_s=now, camera_frame='color_optical',
                      camera_serial=camera_serial, units='m',
                      object_id='zhu_pian', cad_sha256=self.cad_sha256,
                      cad_scale_m=0.001, instances=instances, error=error)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_name(self.output.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            with temporary.open('x', encoding='utf-8') as stream:
                json.dump(packet, stream, ensure_ascii=False, allow_nan=False)
                stream.write('\n')
            os.replace(str(temporary), str(self.output))
        finally:
            if temporary.exists():
                temporary.unlink()
        return packet

    def reset_tracking(self):
        # IDs can be re-used after camera reconnection: change session as well.
        self.session = uuid.uuid4().hex
        self.sequence = 0
