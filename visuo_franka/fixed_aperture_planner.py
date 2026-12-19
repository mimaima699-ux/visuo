"""Next tactile probe from CAD uncertainty, with an unchanged gripper opening.

Predictions sweep the actual mounted taxels by translating the HAND. They do
not simulate finger closing and never enter the measured contact cloud.
"""
import numpy as np

from adaptive_touch import ExplorerConfig, PoseBelief, tactile_initial_hypotheses
from adaptive_small_step_worker import pad_plane_axes, probe_from_geometry
from trajectory import transform
from fixed_aperture_policy import require_fixed_hand


class FixedApertureProbe:
    def __init__(self, mounted):
        self.origins, self.directions = mounted.origins, mounted.directions
        if len(self.origins) != 270:
            raise ValueError('固定开口预测需要两块各135个已核对测点')

    def predict(self, surface, object_pose, start_pose, direction_base, travel):
        obj, hand = transform(object_pose), transform(start_pose)
        direction = np.asarray(direction_base, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all() or abs(np.linalg.norm(direction)-1.) > .001:
            raise ValueError('固定开口试探方向无效')
        origins = self.origins @ hand[:3, :3].T+hand[:3, 3]
        inward = self.directions @ hand[:3, :3].T
        eligible = inward @ direction > .99
        local = (origins-obj[:3, 3]) @ obj[:3, :3]
        dirs = np.repeat((direction @ obj[:3, :3])[None], len(origins), axis=0)
        hits, rays, _ = surface.query_mesh.ray.intersects_location(local*1000., dirs, multiple_hits=False)
        distances = np.full(len(origins), np.inf)
        points = np.zeros_like(origins)
        if len(rays):
            distance = np.einsum('ij,ij->i', hits*.001-local[rays], dirs[rays])
            good = eligible[rays] & (distance >= 0) & (distance <= travel)
            rays, distance, hits = rays[good], distance[good], hits[good]
            distances[rays] = distance
            points[rays] = hits*.001 @ obj[:3, :3].T+obj[:3, 3]
        first = distances.min()
        # The executor stops advancing at FIRST touch. A 0.3mm band would
        # predict contacts requiring additional indentation that is never
        # commanded here. Only numerically coincident first hits contribute.
        active = np.isfinite(distances) & (distances <= first+.00001)
        return dict(contact=bool(active.any()), points=points[active],
                    signature=np.r_[float(active.any()), first/travel if active.any() else 1., active.astype(float)])


class FixedApertureExplorer:
    """Feedback loop, not a precomputed number or list of robot moves."""
    def __init__(self, surface, geometry, kin, robot, collision_free, config=None):
        self.surface, self.geometry, self.kin = surface, geometry, kin
        self.origin_robot = robot
        self.anchor = transform(robot['O_T_EE'])
        self.width = robot['width_m']
        self.tool = transform(robot['F_T_EE'])
        self.config = config or ExplorerConfig.small_translation(
            max_sites=1000000, max_empty_sites=6, max_scoring_hypotheses=4)
        self.collision_free = collision_free
        mounted = probe_from_geometry(geometry, kin, robot, max_travel_m=.002)
        self.probe = FixedApertureProbe(mounted)
        self.tangents = pad_plane_axes(mounted, robot['O_T_EE'])
        self.normals = np.array([mounted.directions[0], mounted.directions[135]]) @ self.anchor[:3, :3].T
        self.belief = None
        self.initialization = None
        self.attempted = set()
        self.contact_lanes = set()
        self.pending_lane = None
        self.records = []

    def require_fixed_opening(self, robot):
        require_fixed_hand(robot, self.origin_robot)

    def transfer_clear(self, current, target):
        """Check sampled pad sweeps against measured contacts and plausible CADs.

        This does not model shells, fixtures, cables, or unobserved obstacles.
        Before any contact there is no CAD pose to use as a clearance model.
        """
        delta = target[:3, 3]-current[:3, 3]
        distance = np.linalg.norm(delta)
        if distance < 1e-9:
            return True
        origins = self.probe.origins @ current[:3, :3].T+current[:3, 3]
        if self.belief is not None and self.belief.points:
            points = np.asarray(self.belief.points)
            relative = points[None, :, :]-origins[:, None, :]
            along = np.clip(relative @ (delta/distance), 0., distance)
            separation = np.linalg.norm(relative-along[:, :, None]*(delta/distance), axis=2)
            if np.min(separation) < .0002:
                return False
            for pose, weight in zip(self.belief.poses, self.belief.weights):
                if weight < self.belief.weights.max()*.1:
                    continue
                local = (origins-pose[:3, 3]) @ pose[:3, :3]
                if self.surface.query_mesh.contains(local*1000.).any():
                    return False
                direction = (delta/distance) @ pose[:3, :3]
                hits, rays, _ = self.surface.query_mesh.ray.intersects_location(
                    local*1000., np.repeat(direction[None], len(local), axis=0), multiple_hits=False)
                if len(rays):
                    travel = (hits*.001-local[rays]) @ direction
                    if np.any((travel >= 0) & (travel <= distance+.0002)):
                        return False
        return True

    def observe(self, observation):
        points = observation['points_base_m']
        if len(points) and self.pending_lane is not None:
            self.contact_lanes.add(self.pending_lane)
        self.pending_lane = None
        if points and self.belief is None:
            if (observation.get('geometry_verified') is not True or
                    observation.get('fixed_object') is not True or observation.get('synchronized') is not True):
                raise ValueError('真实几何、固定物体或同步条件不足')
            self.initialization = tactile_initial_hypotheses(self.surface, points, observation['hand_pose_base'])
            self.belief = PoseBelief(self.surface, self.initialization['poses'], self.config)
        self.records.append(observation)
        return None if self.belief is None else self.belief.observe(observation)

    def _key(self, pose, side):
        return tuple(np.round((pose[:3, 3]-self.anchor[:3, 3])/.00025).astype(int))+(side,)

    def _lane(self, pose, side):
        # Retracting along the pad normal does not expose different surface
        # locations on the next sweep. Do not count it as a new contact lane.
        return tuple(np.round(self.tangents@(pose[:3, 3]-self.anchor[:3, 3])/.00025).astype(int))+(side,)

    def propose(self, robot):
        self.require_fixed_opening(robot)
        current = transform(robot['O_T_EE'])
        state = None if self.belief is None else self.belief.assess()
        if state is not None and state['should_stop']:
            return dict(action='stop', **state)
        directions = list(self.tangents)
        if state is not None:
            for weak in state['weak_directions_normalized']:
                v = self.tangents.T @ self.tangents @ np.asarray(weak[:3])
                if np.linalg.norm(v) > .1:
                    directions.append(v/np.linalg.norm(v))
        # Feedback may change slightly while stopped. Keep measured position
        # and clearance checks, but never turn that rotation into a new target.
        waypoint_origin = current.copy()
        waypoint_origin[:3, :3] = self.anchor[:3, :3]
        waypoints = [waypoint_origin]
        # Longer lateral sweeps require measured points and a CAD clearance check.
        distances = (.0005, .001)
        if self.belief is not None and self.belief.points:
            distances += (.0015, .002)
        for axis in directions:
            for sign in (-1, 1):
                for distance in distances:
                    target = waypoint_origin.copy()
                    target[:3, 3] += sign*distance*axis
                    waypoints.append(target)
        scored, seen = [], set()
        for waypoint in waypoints:
            for side, normal in enumerate(self.normals):
                key = self._key(waypoint, side)
                if key in self.attempted or key in seen or self._lane(waypoint, side) in self.contact_lanes:
                    continue
                seen.add(key)
                delta = waypoint[:3, 3]-self.anchor[:3, 3]
                available = -float(delta@normal)+np.sqrt(max(0.,
                    self.config.workspace_radius_m**2-float(delta@delta)+float(delta@normal)**2))
                travel = min(.002, available)
                if np.linalg.norm(delta) > self.config.workspace_radius_m or travel < .0003:
                    continue
                endpoint = waypoint.copy(); endpoint[:3, 3] += normal*travel
                if (not self.collision_free(current, waypoint) or
                        not self.collision_free(waypoint, endpoint) or
                        not self.transfer_clear(current, waypoint)):
                    continue
                item = dict(action='translate_probe_retract', waypoint_hand_pose_base=waypoint.tolist(),
                    lateral_transfer_m=float(np.linalg.norm(waypoint[:3, 3]-current[:3, 3])),
                    probe_direction_base=normal.tolist(), max_probe_travel_m=travel,
                    pad_module_id=('13', '17')[side], fixed_width_m=self.width,
                    pad_transfer_clearance_checked=self.belief is not None,
                    predicted_points_are_measurements=False)
                if self.belief is None:
                    # Before the first measured point there is no CAD pose.
                    # Prefer unexplored taxel sweeps with the shortest transfer.
                    distance = np.linalg.norm(waypoint[:3, 3]-current[:3, 3])
                    item.update(score=travel/.002-distance/.002,
                        decision_basis=dict(mode='tactile_bootstrap',
                            selection='unvisited reachable fixed-aperture sweep; no pose claimed'))
                else:
                    ids = np.argsort(self.belief.weights)[::-1][:self.config.max_scoring_hypotheses]
                    weights = self.belief.weights[ids]; weights = weights/weights.sum()
                    information = np.zeros((6, 6)); predictions = []; new_counts = []
                    for index, weight in zip(ids, weights):
                        pose = self.belief.poses[index]
                        prediction = self.probe.predict(self.surface, pose, waypoint, normal, travel)
                        predictions.append(prediction)
                        novel, keys = [], set()
                        for point in prediction['points']:
                            voxel = tuple(np.round(point/self.config.voxel_m).astype(int))
                            if voxel not in self.belief.seen and voxel not in keys:
                                keys.add(voxel); novel.append(point)
                        new_counts.append(len(novel))
                        if novel:
                            jac, _ = self.surface.contact_jacobian(np.asarray(novel), pose)
                            information += weight*(jac.T@jac)
                    probability = float(sum(w*p['contact'] for w,p in zip(weights, predictions)))
                    if probability < .15:
                        continue
                    before = np.asarray(state['information'])+.05*np.eye(6)
                    gain = float(np.linalg.slogdet(before+information)[1]-np.linalg.slogdet(before)[1])
                    signatures = np.array([p['signature'] for p in predictions])
                    disagreement = float(np.sum(weights[:, None]*(signatures-weights@signatures)**2))
                    if gain <= 1e-8 and disagreement <= 1e-8:
                        continue
                    weak = np.asarray(state['weak_directions_normalized'])[:6-state['local_constraint_rank']]
                    weak_gain = float(np.trace(weak@information@weak.T)) if len(weak) else 0.
                    item.update(score=gain+2*disagreement+.01*float(weights@new_counts),
                        expected_information_gain=gain, expected_new_contact_voxels=float(weights@new_counts),
                        hypothesis_disagreement=disagreement, expected_weak_direction_information=weak_gain,
                        decision_basis=dict(mode='CAD_pose_and_measured_contact_feedback',
                            local_constraint_rank=state['local_constraint_rank'],
                            weak_pose_directions_normalized=state['weak_directions_normalized'],
                            selection='new contact information and pose-candidate discrimination'))
                scored.append((item['score'], key, item))
        if not scored:
            return dict(action='stop', complete=False, full_object_pose_available=False,
                        reason='no_reachable_informative_fixed_aperture_probe', state=state)
        scored.sort(key=lambda x:x[0], reverse=True)
        selected = scored[0][2]
        self.attempted.add(scored[0][1])
        self.pending_lane = self._lane(transform(selected['waypoint_hand_pose_base']),
                                       ('13', '17').index(selected['pad_module_id']))
        selected.update(state=state, ranked_alternatives=[row[2].copy() for row in scored[:5]])
        return selected
