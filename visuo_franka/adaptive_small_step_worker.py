#!/usr/bin/env python3
"""Host CAD worker for unloaded, observation-driven small ROS translations.

No camera/ROS imports or motion commands. Decisions only use verified measured
contacts; the ROS adapter checks stops, unloading, feedback and motion bounds.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import trimesh

from adaptive_touch import (AdaptiveExplorer, CADSurface, ExplorerConfig,
                            PoseBelief, tactile_initial_hypotheses)
from adaptive_touch_review import spatial_observation
from tactile_pose import load_geometry
from tactile_core import atomic_json
from trajectory import transform


def small_step_geometry_gaps(path):
    """List all missing spatial prerequisites without promoting a draft mount."""
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    gaps = []
    if config.get('calibrated') is not True:
        gaps.append('安装坐标尚未核验（calibrated=false）')
    for key in ('13', '17'):
        info = config.get('modules', {}).get(key, {})
        if not info.get('link'):
            gaps.append('逻辑侧'+key+'未对应到机器人手指link')
        if info.get('link_from_sensor') is None:
            gaps.append('逻辑侧'+key+'缺少传感器到手指的安装变换')
        if info.get('taxel_order_verified') is not True:
            gaps.append('逻辑侧'+key+'的真实测点编号/方向尚未核验')
        inward = np.asarray(info.get('inward_normal_sensor'), dtype=float)
        if (inward.shape != (3,) or not np.isfinite(inward).all() or
                not np.isclose(np.linalg.norm(inward), 1.)):
            gaps.append('逻辑侧'+key+'缺少已验证的内向法向')
    return gaps


def load_small_step_geometry(path):
    gaps = small_step_geometry_gaps(path)
    if gaps:
        raise ValueError('自主连续流程暂不能启动：\n- '+'\n- '.join(gaps))
    geometry, kin = load_geometry(path)
    return geometry, kin


def pad_plane_axes(probe, ee_pose):
    normal = probe.directions[0]
    if not np.allclose(np.abs(probe.directions @ normal), 1., atol=.001):
        raise ValueError('当前小步适配要求两块触面平行')
    if not np.allclose(probe.directions[-1] @ normal, -1., atol=.001):
        raise ValueError('两块传感器的内向法向必须相向')
    tangent = np.eye(3)[int(np.argmin(np.abs(normal)))]
    tangent -= (tangent @ normal)*normal
    tangent /= np.linalg.norm(tangent)
    return np.stack([tangent, np.cross(normal, tangent)]) @ transform(ee_pose)[:3, :3].T


def session_observation(control, index, geometry, kin):
    site = control/'sites'/'{:02d}'.format(index)
    summary = json.loads((site/'summary.json').read_text())
    if not summary.get('stop_confirmed') or summary.get('error'):
        raise RuntimeError('本处采集故障，不能进行自主决策')
    start = json.loads((site/'plan.json').read_text())['initial_robot']
    points, seen = [], set()
    for line in (site/'events.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event.get('type') != 'press_sample' or not event.get('accepted'):
            continue
        packet, robot = event['tactile'], event['robot']
        key = (packet['session_id'], packet['sequence'])
        if key in seen:
            continue
        seen.add(key)
        observed = spatial_observation(packet, robot, geometry, kin, robot['O_T_EE'], True)
        points.extend(observed['points_base_m'])
    return dict(points_base_m=points, hand_pose_base=start['O_T_EE'], geometry_verified=True,
                fixed_object=True, synchronized=True, stop_confirmed=True), start


def probe_from_geometry(geometry, kin, robot, max_travel_m=None):
    """Map actual open pad rays to the measured EE frame, no symmetric mount assumption."""
    fingers = np.asarray(robot['finger_positions_m'], dtype=float)
    if (fingers.shape != (2,) or not np.isfinite(fingers).all() or
            np.any(fingers < 0) or np.any(fingers > .041) or
            not np.isclose(fingers.sum(), robot['width_m'], atol=1e-5)):
        raise ValueError('预测触面需要有效实测夹爪开口和手指位置')
    # Use the current, confirmed-unloaded opening for predicted closure travel.
    links = kin.forward(dict(zip(geometry['finger_joint_names'], fingers)))
    ee = transform(robot['F_T_EE'])
    origins, directions = [], []
    for key in ('13', '17'):
        info = geometry['modules'][key]
        if info.get('taxel_order_verified') is not True:
            raise ValueError('模块'+key+'的真实测点编号尚未核验')
        inward = np.asarray(info.get('inward_normal_sensor'), dtype=float)
        if inward.shape != (3,) or not np.isfinite(inward).all() or not np.isclose(np.linalg.norm(inward), 1.):
            raise ValueError('模块'+key+'需要已验证的传感器内向法向')
        mount = np.linalg.inv(ee) @ transform(links[info['link']]) @ transform(info['link_from_sensor'])
        local = np.asarray(info['taxel_positions_m'])
        origins.extend(local @ mount[:3, :3].T+mount[:3, 3])
        directions.extend(np.repeat((mount[:3, :3] @ inward)[None, :], len(local), axis=0))
    travel = min(.010, (robot['width_m']-.020)/2) if max_travel_m is None else max_travel_m
    return MountedPadProbe(origins, directions, max_travel_m=travel)


class MountedPadProbe:
    """Adapter of verified arbitrary sensor rays to the planner's probe interface."""
    def __init__(self, origins_ee, inward_ee, max_travel_m):
        self.origins = np.asarray(origins_ee, dtype=float)
        self.directions = np.asarray(inward_ee, dtype=float)
        self.travel = max_travel_m
        if (self.origins.ndim != 2 or self.origins.shape[1] != 3 or not len(self.origins) or
                self.directions.shape != self.origins.shape or
                not np.isfinite(self.origins).all() or not np.isfinite(self.directions).all() or
                not np.allclose(np.linalg.norm(self.directions, axis=1), 1.)):
            raise ValueError('触面射线需要有限坐标和单位方向')
        if not 0 < self.travel <= .010:
            raise ValueError('张开状态没有可用预测闭合行程')

    def predict(self, surface, object_pose, hand_pose):
        obj, hand = transform(object_pose), transform(hand_pose)
        origins = self.origins @ hand[:3, :3].T+hand[:3, 3]
        directions = self.directions @ hand[:3, :3].T
        local = (origins-obj[:3, 3]) @ obj[:3, :3]
        dirs = directions @ obj[:3, :3]
        locations, rays, _ = surface.query_mesh.ray.intersects_location(local*1000., dirs, multiple_hits=False)
        distance = np.full(len(origins), np.inf)
        base_points = np.zeros_like(origins)
        if len(rays):
            travel = np.einsum('ij,ij->i', locations*.001-local[rays], dirs[rays])
            good = (travel >= 0) & (travel <= self.travel)
            rays, travel, locations = rays[good], travel[good], locations[good]
            distance[rays] = travel
            base_points[rays] = locations*.001 @ obj[:3, :3].T+obj[:3, 3]
        first = distance.min()
        active = np.isfinite(distance) & (distance <= first+.0007)
        return dict(contact=bool(active.any()), points=base_points[active],
                    signature=np.r_[float(active.any()), first/self.travel if active.any() else 1., active.astype(float)])


class SmallStepWorker:
    def __init__(self, control, geometry_path, mesh_path):
        self.control = Path(control)
        self.geometry, self.kin = load_small_step_geometry(geometry_path)
        # Check required ray geometry before publishing readiness, not only
        # after the first real contact. Identity EE here only changes frames.
        test_robot = dict(finger_positions_m=[.03, .03], width_m=.06, F_T_EE=np.eye(4).tolist())
        pad_plane_axes(probe_from_geometry(self.geometry, self.kin, test_robot), np.eye(4))
        mesh = trimesh.load(mesh_path, force='mesh')
        mesh.apply_scale(.001)
        self.surface = CADSurface(mesh)
        self.belief = None
        self.processed = set()
        self.anchor = None
        self.initialization = None

    def decide(self, request):
        index = request['site_index']
        observed, start = session_observation(self.control, index, self.geometry, self.kin)
        if self.belief is None:
            self.initialization = tactile_initial_hypotheses(self.surface, observed['points_base_m'], start['O_T_EE'])
            self.belief = PoseBelief(self.surface, self.initialization['poses'], ExplorerConfig.small_translation())
            self.anchor = transform(start['O_T_EE'])
        if index not in self.processed:
            self.belief.observe(observed)
            self.processed.add(index)
        robot = request['robot']
        probe = probe_from_geometry(self.geometry, self.kin, robot)
        # Translation in the pad plane avoids lateral motion along the closing
        # direction after release. The direction within that plane is adaptive.
        axes = pad_plane_axes(probe, robot['O_T_EE'])
        explorer = AdaptiveExplorer(self.belief, probe,
            self.anchor, collision_free=lambda *_:True, translation_axes_base=axes)
        # lambda above asserts no environment certificate: ROS requires an
        # explicit clearance confirmation for the entire 3mm local region.
        decision = explorer.propose(robot['O_T_EE'])
        atomic_json(self.control/'adaptive_state.json', dict(visual_used=False,
            initialization=self.initialization, state=self.belief.assess(), decision=decision,
            contact_points_base_m=[p.tolist() for p in self.belief.points],
            environment_collision_checked=False, local_clearance_source='required现场3mm净空间确认'))
        return decision


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--check-only', action='store_true', help='只核验几何和CAD，不采集、不运行ROS')
    a = p.parse_args()
    # Validate geometry before a capture or any ROS motion can start.
    try:
        worker = SmallStepWorker(a.control, a.geometry, a.mesh)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if a.check_only:
            p.exit(4, str(exc)+'\n未启动串口、ROS或运动；不要仅修改calibrated标记跳过核验。\n')
        raise
    if a.check_only:
        print('纯触觉小步几何/CAD配置检查通过；不代表已完成实机标定验证。')
        raise SystemExit(0)
    decisions = a.control.parent/'adaptive'
    decisions.mkdir(parents=True, exist_ok=True)
    atomic_json(decisions/'ready.json', dict(ready=True, visual_used=False, geometry_calibrated=True,
        max_segment_m=.001, radius_from_origin_m=.003))
    last = None
    began = time.monotonic()
    while time.monotonic()-began < 660:
        try:
            request = json.loads((decisions/'request.json').read_text())
        except FileNotFoundError:
            time.sleep(.02)
            continue
        if request['request_id'] != last:
            decision_began = time.monotonic()
            try:
                decision = worker.decide(request)
                response = dict(request_id=request['request_id'], decision=decision,
                                duration_s=time.monotonic()-decision_began)
            except Exception as exc:
                response = dict(request_id=request['request_id'], error=str(exc))
            atomic_json(decisions/'response.json', response)
            last = request['request_id']
        time.sleep(.02)
