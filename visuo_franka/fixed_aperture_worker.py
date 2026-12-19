#!/usr/bin/env python3
"""Host CAD decisions for fixed-aperture arm exploration; no hardware commands."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import trimesh

from adaptive_touch import CADSurface
from adaptive_small_step_worker import load_small_step_geometry, probe_from_geometry, pad_plane_axes
from adaptive_touch_review import spatial_observation
from fixed_aperture_planner import FixedApertureExplorer
from tactile_core import atomic_json


class FixedApertureWorker:
    def __init__(self, control, geometry_path, mesh_path):
        self.control = Path(control)
        self.geometry, self.kin = load_small_step_geometry(geometry_path)
        pad_plane_axes(probe_from_geometry(self.geometry, self.kin,
            dict(finger_positions_m=[.03, .03], width_m=.06, F_T_EE=np.eye(4).tolist()),
            max_travel_m=.002), np.eye(4))
        mesh = trimesh.load(mesh_path, force='mesh'); mesh.apply_scale(.001)
        self.surface = CADSurface(mesh)
        self.explorer = None
        self.processed = set()

    def decide(self, request):
        if self.explorer is None:
            self.explorer = FixedApertureExplorer(self.surface, self.geometry, self.kin,
                request['origin_robot'], collision_free=lambda *_:True)
        index = request.get('previous_episode')
        if index is not None and index not in self.processed:
            folder = self.control/'episodes'/str(index)
            report = json.loads((folder/'summary.json').read_text())
            continuous = request.get('continuous_controller') is True
            if continuous:
                ready = (report.get('continuous_controller') is True and
                         report.get('phase_settled') is True and report.get('completed') is True and
                         report.get('stop_confirmed') is False)
            else:
                ready = report.get('stop_confirmed') is True
            if not ready or report.get('unloaded') is not True or report.get('error'):
                raise RuntimeError('上一段稳定或机械臂退离未确认；不能选择下一动作')
            points, sequences = [], set()
            for line in (folder/'events.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row['type'] != 'contact_sample':
                    continue
                p, r = row['tactile'], row['robot']
                identity = (p['session_id'], p['sequence'])
                if identity in sequences:
                    continue
                sequences.add(identity)
                obs = spatial_observation(p, r, self.geometry, self.kin, r['O_T_EE'], True)
                points.extend(obs['points_base_m'])
            self.explorer.observe(dict(points_base_m=points,
                hand_pose_base=report['contact_pose_base'], geometry_verified=True,
                synchronized=True, fixed_object=True, stop_confirmed=not continuous))
            self.processed.add(index)
        decision = self.explorer.propose(request['robot'])
        belief = self.explorer.belief
        cloud = [] if belief is None else [p.tolist() for p in belief.points]
        atomic_json(self.control/'adaptive_state.json', dict(visual_used=False, fixed_width_m=self.explorer.width,
            initialization=self.explorer.initialization, state=None if belief is None else belief.assess(),
            decision=decision, measured_contact_points_base_m=cloud,
            environment_collision_checked=False, clearance_source='explicit local workspace confirmation'))
        if cloud:
            with (self.control/'measured_contacts.ply').open('w') as stream:
                stream.write('ply\nformat ascii 1.0\nelement vertex '+str(len(cloud))+
                    '\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
                for point in cloud:
                    stream.write(' '.join(str(v) for v in point)+'\n')
        return decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    try:
        worker = FixedApertureWorker(a.control, a.geometry, a.mesh)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(4, str(exc)+'\n未启动串口、ROS或运动。\n')
    if a.check_only:
        print('固定开口探索的几何与CAD配置通过；未连接硬件。')
        return
    directory = a.control.parent/'fixed_aperture'
    atomic_json(directory/'ready.json', dict(ready=True, fixed_aperture=True, geometry_verified=True))
    last, began = None, time.monotonic()
    while time.monotonic()-began < 660:
        try:
            request = json.loads((directory/'request.json').read_text())
        except FileNotFoundError:
            time.sleep(.02); continue
        if request['request_id'] != last:
            try:
                response = dict(request_id=request['request_id'], decision=worker.decide(request))
            except Exception as exc:
                response = dict(request_id=request['request_id'], error=str(exc))
            atomic_json(directory/'response.json', response)
            last = request['request_id']
        time.sleep(.02)


if __name__ == '__main__':
    main()
