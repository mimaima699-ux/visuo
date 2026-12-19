"""Observation-driven tactile exploration of a fixed, known CAD object.

No ROS or hardware access. A deployment supplies verified geometry, an initial
pose search distribution, collision checking and capture/release/move adapters.
Predicted CAD contacts are used for action scoring, never added as measurements.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from trajectory import transform


def deployment_gaps(geometry, environment, motion):
    """Evidence-based capability report; does not activate or relax a controller."""
    gaps = []
    modules = geometry.get('modules', {})
    if geometry.get('calibrated') is not True:
        gaps.append('sensor_mount_and_taxel_geometry_not_verified')
    for key in ('13', '17'):
        info = modules.get(key, {})
        if not info.get('link') or info.get('link_from_sensor') is None:
            gaps.append('module_'+key+'_base_transform_missing')
        if info.get('taxel_order_verified') is not True:
            gaps.append('module_'+key+'_serial_to_vendor_index_not_verified')
    if environment.get('verified') is not True or not environment.get('swept_volume_check'):
        gaps.append('real_fixture_and_gripper_swept_collision_check_missing')
    if not motion.get('supports_rotation'):
        gaps.append('arm_adapter_cannot_execute_viewpoint_rotations')
    if not motion.get('supports_retract_reapproach'):
        gaps.append('retract_and_reapproach_adapter_missing')
    if not motion.get('loaded_unloaded_cycle_validated'):
        gaps.append('tactile_loading_and_unloading_cycle_not_validated')
    if not motion.get('pose_search_prior_verified'):
        gaps.append('initial_pose_search_region_or_visual_prior_not_verified')
    return gaps


def moved(pose, translation, rotation):
    """Base-frame increments, rotation about the current hand origin."""
    result = transform(pose).copy()
    result[:3, 3] += np.asarray(translation)
    result[:3, :3] = Rotation.from_rotvec(rotation).as_matrix() @ result[:3, :3]
    return result


def pose_error(a, b):
    a, b = transform(a), transform(b)
    return (float(np.linalg.norm(a[:3, 3]-b[:3, 3])),
            float(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()))


@dataclass(frozen=True)
class ExplorerConfig:
    noise_m: float = .0007
    voxel_m: float = .001
    translation_step_m: float = .004
    rotation_step_rad: float = math.radians(12)
    workspace_radius_m: float = .020
    workspace_rotation_rad: float = math.radians(55)
    min_contacts: int = 12
    min_sites: int = 3
    min_stable_updates: int = 3
    translation_tolerance_m: float = .001
    rotation_tolerance_rad: float = math.radians(5)
    max_sites: int = 12
    max_empty_sites: int = 3
    allow_rotation: bool = True
    step_multipliers: tuple = (1.,)
    max_scoring_hypotheses: int = 24
    max_fit_evaluations: int = 40
    incremental_surface_fit: bool = False

    def __post_init__(self):
        values = [self.noise_m, self.voxel_m, self.translation_step_m,
                  self.rotation_step_rad, self.workspace_radius_m,
                  self.workspace_rotation_rad, self.translation_tolerance_m,
                  self.rotation_tolerance_rad]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('探索参数必须是正有限数')
        if min(self.min_contacts, self.min_sites, self.min_stable_updates,
               self.max_sites, self.max_empty_sites, self.max_scoring_hypotheses,
               self.max_fit_evaluations) < 1:
            raise ValueError('探索次数必须为正数')
        if (not self.step_multipliers or not np.isfinite(self.step_multipliers).all() or
                min(self.step_multipliers) <= 0 or max(self.step_multipliers) > 3):
            raise ValueError('步长倍率必须在(0,3]范围内')

    @classmethod
    def small_translation(cls, **overrides):
        values = dict(translation_step_m=.0005, workspace_radius_m=.003,
                      allow_rotation=False, step_multipliers=(1., 2.),
                      voxel_m=.00025, max_sites=16, max_empty_sites=4,
                      max_scoring_hypotheses=4, max_fit_evaluations=12,
                      incremental_surface_fit=True)
        values.update(overrides)
        return cls(**values)


class CADSurface:
    """Exact triangle queries in mm to avoid metre-scale triangle tolerances."""
    def __init__(self, mesh):
        if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight:
            raise ValueError('需要封闭CAD网格')
        if not np.isfinite(mesh.vertices).all() or not .001 <= max(mesh.extents) <= .5:
            raise ValueError('CAD应为1–500mm的米制网格')
        self.mesh = mesh.copy()
        self.query_mesh = mesh.copy()
        self.query_mesh.apply_scale(1000.)
        self.proximity = trimesh.proximity.ProximityQuery(self.query_mesh)
        self.scale = max(float(max(mesh.extents)), .01)

    def nearest(self, points_base, pose):
        pose = transform(pose)
        local = (np.asarray(points_base)-pose[:3, 3]) @ pose[:3, :3]
        nearest, distance, faces = self.proximity.on_surface(local*1000.)
        normals = self.mesh.face_normals[faces] @ pose[:3, :3].T
        nearest_base = nearest*.001 @ pose[:3, :3].T + pose[:3, 3]
        # Near the surface, nearest face normal supplies signed plane distance.
        # Use unsigned distance for fitting, plane Jacobians for local rank.
        return nearest_base, distance*.001, normals

    def contact_jacobian(self, points, pose):
        _, distance, normals = self.nearest(points, pose)
        arm = np.asarray(points)-np.asarray(pose)[:3, 3]
        jac = np.column_stack((normals, np.cross(arm, normals)/self.scale))
        return jac, distance


def tactile_initial_hypotheses(surface, actual_points_base, hand_pose,
                               grid_size=3, max_hypotheses=24):
    """Coarse CAD orientation/centre search from actual contacts, no vision.

    Assumes the fixed object lies within one CAD bounding radius of the observed
    contact centroid. The finite search retains different orientations and does
    not claim that a single touch identifies a unique or global pose.
    """
    points = np.asarray(actual_points_base, dtype=float).reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('纯触觉初始化需要真实空间触点；仅合力或空点云不能初始化')
    if grid_size < 2 or max_hypotheses < 2:
        raise ValueError('纯触觉初始化需要多个位置和方向候选')
    from tactile_registration import rotation_seeds
    hand = transform(hand_pose)
    model, _ = trimesh.sample.sample_surface(surface.mesh, 2000, seed=912)
    tree = cKDTree(model)
    radius = float(np.linalg.norm(surface.mesh.extents)/2)
    centre = points.mean(axis=0)
    cad_centre = surface.mesh.bounds.mean(axis=0)
    grid = np.linspace(-radius, radius, grid_size)
    offsets = np.array(np.meshgrid(grid, grid, grid, indexing='ij')).reshape(3, -1).T
    centers = centre+offsets @ hand[:3, :3].T
    candidates = []
    # One best translation per discrete orientation keeps unresolved rotations
    # alive instead of calling the lowest surface residual a unique solution.
    for orientation in rotation_seeds():
        rotation = hand[:3, :3] @ orientation
        translations = centers-cad_centre @ rotation.T
        local = (points[None, :, :]-translations[:, None, :]) @ rotation
        distance = tree.query(local.reshape(-1, 3))[0].reshape(len(centers), -1)
        score = np.mean(np.minimum(distance, .010)**2, axis=1)
        index = int(np.argmin(score))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, translations[index]
        candidates.append((float(score[index]), pose))
    candidates.sort(key=lambda x:x[0])
    return dict(poses=[p.tolist() for _, p in candidates[:max_hypotheses]],
        source='measured_contacts_and_known_CAD_only', visual_used=False,
        unique_pose_claimed=False, contact_count=len(points),
        search_center_base_m=centre.tolist(), search_half_range_m=radius,
        limitation='finite coarse orientation/translation search, not a global initialization guarantee')


class ParallelJawProbe:
    """Ideal pad rays for predicted binary contact and a separate test sensor.

    Geometry is hand X/Z tangential, hand +/-Y closing. Real installations must
    supply their verified taxel positions and mounting; defaults are test only.
    """
    def __init__(self, taxels_xz, open_gap_m=.060, min_gap_m=.004, band_m=.0007):
        self.xz = np.asarray(taxels_xz, dtype=float)
        if self.xz.ndim != 2 or self.xz.shape[1] != 2 or not np.isfinite(self.xz).all():
            raise ValueError('触面坐标应为有限Nx2米制数组')
        if not 0 < min_gap_m < open_gap_m or band_m <= 0:
            raise ValueError('触面净间距范围无效')
        self.open_gap, self.min_gap, self.band = open_gap_m, min_gap_m, band_m

    def predict(self, surface, object_pose, hand_pose):
        hand, obj = transform(hand_pose), transform(object_pose)
        local = np.vstack([np.column_stack((self.xz[:, 0],
                    np.full(len(self.xz), side*self.open_gap/2), self.xz[:, 1]))
                    for side in (1, -1)])
        directions = np.repeat([[0., -1., 0.], [0., 1., 0.]], len(self.xz), axis=0)
        base = local @ hand[:3, :3].T + hand[:3, 3]
        base_dir = directions @ hand[:3, :3].T
        origins_obj = (base-obj[:3, 3]) @ obj[:3, :3]
        dirs_obj = base_dir @ obj[:3, :3]
        locations, rays, faces = surface.query_mesh.ray.intersects_location(
            origins_obj*1000., dirs_obj, multiple_hits=False)
        travel = np.full(len(base), np.inf)
        hit_points = np.zeros_like(base)
        if len(rays):
            dist = np.einsum('ij,ij->i', locations*.001-origins_obj[rays], dirs_obj[rays])
            valid = (dist >= 0) & (dist <= (self.open_gap-self.min_gap)/2)
            rays, dist, locations = rays[valid], dist[valid], locations[valid]
            travel[rays] = dist
            hit_points[rays] = locations*.001 @ obj[:3, :3].T + obj[:3, 3]
        first = float(travel.min())
        active = np.isfinite(travel) & (travel <= first+self.band)
        return dict(contact=bool(active.any()),
                    width_m=self.open_gap-2*first if active.any() else self.min_gap,
                    mask=active, points=hit_points[active],
                    signature=np.r_[float(active.any()),
                        (self.open_gap-2*first)/self.open_gap if active.any() else 0.,
                        active.astype(float)])


class PoseBelief:
    """Maintain several local CAD fits; retain ambiguity with comparable losses."""
    def __init__(self, surface, initial_poses, config=None):
        self.surface, self.config = surface, config or ExplorerConfig()
        if not initial_poses:
            raise ValueError('需初始位姿候选/搜索范围；一次触摸不能保证全局初始化')
        self.poses = [transform(p).copy() for p in initial_poses]
        self.weights = np.ones(len(self.poses))/len(self.poses)
        self.points, self.sites = [], []
        self.seen = set()
        self.empty_sites, self.stable = 0, 0
        self.no_new_contacts = 0
        self.last_pose = None

    def _incremental_fit(self, points, initial):
        """Bounded point-to-plane IRLS; accept only lower exact surface loss.

        Used for small-step latency. All initial hypotheses remain present;
        stalled local fits keep their ambiguity rather than becoming certainty.
        """
        current = initial.copy()
        nearest, distance, normals = self.surface.nearest(points, current)
        def loss(d):
            return float(np.sum(2*(np.sqrt(1+(d/self.config.noise_m)**2)-1)))
        current_loss = loss(distance)
        for _ in range(self.config.max_fit_evaluations):
            residual = np.einsum('ij,ij->i', points-nearest, normals)
            arm = points-current[:3, 3]
            jac = np.column_stack((normals, np.cross(arm, normals)/self.surface.scale))
            weights = 1/np.sqrt(1+(distance/self.config.noise_m)**2)
            matrix = jac.T @ (weights[:, None]*jac)+.02*np.eye(6)
            delta = np.linalg.solve(matrix, jac.T @ (weights*residual))
            translation = delta[:3]
            rotation = delta[3:]/self.surface.scale
            translation *= min(1., .003/max(np.linalg.norm(translation), 1e-12))
            rotation *= min(1., .1/max(np.linalg.norm(rotation), 1e-12))
            if np.linalg.norm(translation) < 1e-7 and np.linalg.norm(rotation) < 1e-5:
                break
            accepted = False
            for fraction in (1., .5, .25):
                target = moved(current, fraction*translation, fraction*rotation)
                dt, dr = pose_error(target, initial)
                if dt > .4*self.surface.scale or dr > .5:
                    continue
                new_nearest, new_distance, new_normals = self.surface.nearest(points, target)
                new_loss = loss(new_distance)
                if new_loss < current_loss-1e-10:
                    current, current_loss = target, new_loss
                    nearest, distance, normals = new_nearest, new_distance, new_normals
                    accepted = True
                    break
            if not accepted:
                break
        return current, current_loss

    def observe(self, observation):
        """Only measured, synchronized coordinates enter the contact cloud."""
        if observation.get('geometry_verified') is not True:
            raise ValueError('测点与安装几何未验证，不能闭环定位')
        if observation.get('fixed_object') is not True or observation.get('synchronized') is not True:
            raise ValueError('需要固定物体和同步的触觉/机器人状态')
        pose = transform(observation['hand_pose_base'])
        points = np.asarray(observation['points_base_m'], dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError('接触点含无效数值')
        if observation.get('predicted_points_are_measurements') is True:
            raise ValueError('模型预测点不能作为实际触觉观测')
        self.sites.append(pose.copy())
        self.empty_sites = self.empty_sites+1 if not len(points) else 0
        before = len(self.points)
        for point in points:
            key = tuple(np.round(point/self.config.voxel_m).astype(int))
            if key not in self.seen:
                self.seen.add(key)
                self.points.append(point.copy())
        added = len(self.points)-before
        self.no_new_contacts = 0 if added else self.no_new_contacts+1
        if not len(self.points):
            return self.assess()
        points = np.asarray(self.points)
        candidates, losses = [], []
        for initial in self.poses:
            if self.config.incremental_surface_fit:
                pose, loss = self._incremental_fit(points, initial)
                candidates.append(pose)
                losses.append(loss)
                continue
            def pose_of(x):
                return moved(initial, x[:3]*self.surface.scale, x[3:])
            def residual(x):
                return self.surface.nearest(points, pose_of(x))[1]/self.config.noise_m
            fit = least_squares(residual, np.zeros(6), loss='soft_l1', max_nfev=self.config.max_fit_evaluations,
                                bounds=(np.r_[[-.4]*3, [-.5]*3], np.r_[[.4]*3, [.5]*3]))
            pose = pose_of(fit.x)
            r = residual(fit.x)
            candidates.append(pose)
            losses.append(float(np.sum(2*(np.sqrt(1+r*r)-1))))
        loss = np.asarray(losses)
        weights = np.exp(-.5*np.clip(loss-loss.min(), 0, 100))
        self.weights = weights/weights.sum()
        self.poses = candidates
        best = self.poses[int(np.argmax(self.weights))]
        dt, dr = (pose_error(best, self.last_pose) if self.last_pose is not None else (np.inf, np.inf))
        self.stable = self.stable+1 if (added and dt < self.config.translation_tolerance_m and
                                       dr < self.config.rotation_tolerance_rad) else 0
        self.last_pose = best.copy()
        return self.assess()

    def assess(self):
        cfg = self.config
        best = self.poses[int(np.argmax(self.weights))]
        info = np.zeros((6, 6))
        rmse, rank = None, 0
        local_sigma = [None, None]
        if self.points:
            jac, distance = self.surface.contact_jacobian(np.asarray(self.points), best)
            # Discard gross mismatches from local precision; never from the cloud.
            jac = jac[distance < 3*cfg.noise_m]
            info = jac.T @ jac
            values, vectors = np.linalg.eigh(info)
            rank = int(np.count_nonzero(values > max(float(values[-1])*.002, .01)))
            rmse = float(np.sqrt(np.mean(distance**2)))
            if rank == 6:
                cov = np.linalg.inv(info)*cfg.noise_m**2
                local_sigma = [float(np.sqrt(np.linalg.eigvalsh(cov[:3, :3])[-1])),
                               float(np.sqrt(np.linalg.eigvalsh(cov[3:, 3:])[-1]))/self.surface.scale]
        values, vectors = np.linalg.eigh(info)
        active = [p for p, w in zip(self.poses, self.weights) if w >= self.weights.max()*.1]
        separation = [pose_error(p, best) for p in active]
        spread = [max((x[0] for x in separation), default=0.),
                  max((x[1] for x in separation), default=0.)]
        unique_sites = []
        for site in self.sites:
            if all(pose_error(site, other)[0] > cfg.voxel_m or
                   pose_error(site, other)[1] > math.radians(2) for other in unique_sites):
                unique_sites.append(site)
        precise = (rank == 6 and local_sigma[0] <= cfg.translation_tolerance_m and
                   local_sigma[1] <= cfg.rotation_tolerance_rad)
        agreement = spread[0] <= cfg.translation_tolerance_m and spread[1] <= cfg.rotation_tolerance_rad
        success = bool(precise and agreement and rmse < 2*cfg.noise_m and
                       len(self.points) >= cfg.min_contacts and len(unique_sites) >= cfg.min_sites and
                       self.stable >= cfg.min_stable_updates)
        reason = ('pose_precision_reached' if success else
                  'insufficient_new_contacts' if self.empty_sites >= cfg.max_empty_sites else
                  'contact_coverage_stalled' if self.no_new_contacts >= cfg.max_empty_sites else
                  'site_budget_exhausted' if len(self.sites) >= cfg.max_sites else 'need_more_information')
        return dict(complete=success, should_stop=reason != 'need_more_information', reason=reason,
            point_count=len(self.points), site_count=len(self.sites), distinct_site_count=len(unique_sites),
            pose_base_object=best.tolist(), local_constraint_rank=rank, surface_rmse_m=rmse,
            local_translation_sigma_m=local_sigma[0], local_rotation_sigma_rad=local_sigma[1],
            candidate_spread_translation_m=spread[0], candidate_spread_rotation_rad=spread[1],
            plausible_candidate_count=len(active), stable_updates=self.stable,
            consecutive_rounds_without_new_contacts=self.no_new_contacts,
            weak_directions_normalized=vectors[:, :max(1, 6-rank)].T.tolist(),
            information=info.tolist(), full_object_pose_available=success,
            confidence_scope='local Gaussian approximation and finite initial hypotheses; not a global certificate')


class AdaptiveExplorer:
    def __init__(self, belief, probe, initial_hand_pose, collision_free, translation_axes_base=None):
        self.belief, self.probe = belief, probe
        self.anchor = transform(initial_hand_pose)
        self.collision_free = collision_free
        self.translation_axes = np.eye(3) if translation_axes_base is None else np.asarray(translation_axes_base, dtype=float)
        if (self.translation_axes.ndim != 2 or self.translation_axes.shape[1] != 3 or
                not len(self.translation_axes) or not np.isfinite(self.translation_axes).all() or
                not np.allclose(self.translation_axes @ self.translation_axes.T, np.eye(len(self.translation_axes)))):
            raise ValueError('平移方向必须为有限正交单位向量')

    def propose(self, current_hand_pose):
        state = self.belief.assess()
        if state['should_stop']:
            return dict(action='stop', **state)
        cfg, current = self.belief.config, transform(current_hand_pose)
        directions = list(self.translation_axes)
        for weak in state['weak_directions_normalized']:
            # Restrict weak-direction proposals to the allowed motion subspace.
            v = self.translation_axes.T @ self.translation_axes @ np.asarray(weak[:3])
            if np.linalg.norm(v) > .1:
                directions.append(v/np.linalg.norm(v))
        targets = []
        for axis in directions:
            for sign in (-1, 1):
                for multiplier in cfg.step_multipliers:
                    targets.append(moved(current, sign*multiplier*cfg.translation_step_m*axis, np.zeros(3)))
        for axis in (np.eye(3) if cfg.allow_rotation else []):
            for sign in (-1, 1):
                for multiplier in (1, 2, 3):
                    # A new surface normal may require passing an edge; local
                    # 1mm translations or one tiny tilt cannot always expose it.
                    targets.append(moved(current, np.zeros(3),
                        sign*multiplier*cfg.rotation_step_rad*axis))
        # Action ranking may use a small diverse subset for latency. Keep ALL
        # hypotheses in the estimator and stop/ambiguity checks above.
        ids = [int(np.argmax(self.belief.weights))]
        while len(ids) < min(len(self.belief.poses), cfg.max_scoring_hypotheses):
            remaining = [i for i in range(len(self.belief.poses)) if i not in ids]
            def diversity(i):
                separation = min(sum(v/s for v, s in zip(pose_error(self.belief.poses[i],
                    self.belief.poses[j]), (self.belief.surface.scale, 1.))) for j in ids)
                return float(self.belief.weights[i])*(.1+separation)
            ids.append(max(remaining, key=diversity))
        weights = self.belief.weights[ids]
        weights = weights/weights.sum()
        scored = []
        evaluated_targets = []
        for target in targets:
            if any(max(pose_error(target, p)) < 1e-7 for p in evaluated_targets):
                continue
            evaluated_targets.append(target)
            dt, dr = pose_error(target, self.anchor)
            if dt > cfg.workspace_radius_m+1e-9 or dr > cfg.workspace_rotation_rad+1e-9:
                continue
            if any(pose_error(target, visited)[0] < cfg.voxel_m*.5 and
                   pose_error(target, visited)[1] < math.radians(2) for visited in self.belief.sites):
                continue
            if not self.collision_free(current, target):
                continue
            predicted, infos, novelties, new_counts = [], [], [], []
            for i in ids:
                pose = self.belief.poses[i]
                guess = self.probe.predict(self.belief.surface, pose, target)
                predicted.append(guess)
                points = np.asarray(guess['points'], dtype=float).reshape(-1, 3)
                # Match measured-cloud deduplication: re-touching an existing
                # voxel cannot promise independent information for planning.
                novel, predicted_voxels = [], set()
                for point in points:
                    key = tuple(np.round(point/cfg.voxel_m).astype(int))
                    if key not in self.belief.seen and key not in predicted_voxels:
                        novel.append(point)
                        predicted_voxels.add(key)
                new_points = np.asarray(novel).reshape(-1, 3)
                jac = (self.belief.surface.contact_jacobian(new_points, pose)[0]
                       if len(new_points) else np.empty((0, 6)))
                infos.append(jac.T @ jac)
                new_counts.append(len(new_points))
                novelties.append(len(new_points)/max(len(points), 1))
            probability = float(sum(w*p['contact'] for w, p in zip(weights, predicted)))
            if probability < .15:
                continue
            expected_info = sum(w*m for w, m in zip(weights, infos))
            # Ridge is for action ranking only; never used for pose success/rank.
            before = np.asarray(state['information'])+.05*np.eye(6)
            gain = float(np.linalg.slogdet(before+expected_info)[1]-np.linalg.slogdet(before)[1])
            signature = np.asarray([p['signature'] for p in predicted])
            average = weights @ signature
            disagreement = float(np.sum(weights[:, None]*(signature-average)**2))
            novelty = float(weights @ novelties)
            if gain <= 1e-8 and disagreement <= 1e-8:
                continue
            weak = np.asarray(state['weak_directions_normalized'])[:6-state['local_constraint_rank']]
            weak_gain = float(np.trace(weak @ expected_info @ weak.T)) if len(weak) else 0.
            step_t, step_r = pose_error(current, target)
            score = gain+2*disagreement+novelty-.05*(step_t/cfg.translation_step_m+step_r/cfg.rotation_step_rad)
            scored.append(dict(target_hand_pose_base=target.tolist(), score=score,
                expected_information_gain=gain, hypothesis_disagreement=disagreement,
                expected_new_coverage=novelty, expected_new_contact_voxels=float(weights @ new_counts),
                expected_weak_direction_information=weak_gain,
                contact_probability=probability))
        if not scored:
            return dict(action='stop', reason='no_admissible_informative_action', complete=False,
                        full_object_pose_available=False, state=state)
        scored.sort(key=lambda x:x['score'], reverse=True)
        chosen = transform(scored[0]['target_hand_pose_base'])
        basis = dict(local_constraint_rank=state['local_constraint_rank'],
            weak_pose_directions_normalized=state['weak_directions_normalized'][:6-state['local_constraint_rank']],
            translation_base_m=(chosen[:3, 3]-current[:3, 3]).tolist(),
            rotation_base_rad=Rotation.from_matrix(chosen[:3, :3] @ current[:3, :3].T).as_rotvec().tolist(),
            selection='highest expected information, candidate disagreement and new coverage minus motion cost',
            rotation_candidates_allowed=cfg.allow_rotation,
            prediction_scope='model forecast; requires the next real contact to validate')
        return dict(action='release_move_recontact', **scored[0], state=state,
                    evaluated_actions=len(scored), scoring_hypotheses=len(ids),
                    retained_pose_hypotheses=len(self.belief.poses),
                    decision_basis=basis, ranked_alternatives=scored[:5],
                    predicted_points_are_measurements=False)


def run_closed_loop(explorer, capture, release, move, record):
    """Autonomous decision/action loop. Adapters must fail closed on any fault.

    Capture returns actual contacts/pose and independently confirmed stop.
    Release must confirm physical clearance before any transfer. A fault never
    triggers a speculative recovery, next move, or fabricated measurement.
    """
    current = explorer.anchor.copy()
    while True:
        observation = capture(current)
        if observation.get('stop_confirmed') is not True:
            raise RuntimeError('采集停止未确认，禁止换点')
        state = explorer.belief.observe(observation)
        current = transform(observation['hand_pose_base'])
        record('belief_update', state=state)
        decision = explorer.propose(current)
        record('decision', decision=decision)
        unloaded = release()
        if unloaded.get('unloaded') is not True or unloaded.get('stop_confirmed') is not True:
            raise RuntimeError('未确认卸载和停止，禁止自主换点')
        if decision['action'] == 'stop':
            return decision
        target = transform(decision['target_hand_pose_base'])
        result = move(current, target)
        if result.get('completed') is not True or result.get('stop_confirmed') is not True:
            raise RuntimeError('自主换点执行或停止未确认')
        current = target
