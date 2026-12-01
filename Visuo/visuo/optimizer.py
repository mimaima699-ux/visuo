"""SE(3) factor-graph pose fusion from Mack et al., ICRA 2025.

One latent pose is optimized per frame. The visual residual is one 6D factor;
each pad contributes a contact and a non-penetration factor. LM uses numerical
Jacobians and an IRLS approximation to the paper's Welsch robust objective.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform_points


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def exp_se3(twist: np.ndarray) -> np.ndarray:
    """SE(3) exponential for [translation, rotation] twist coordinates."""
    twist = np.asarray(twist, dtype=float)
    if twist.shape != (6,):
        raise ValueError("twist must have six components")
    rho, phi = twist[:3], twist[3:]
    theta = np.linalg.norm(phi)
    omega = _skew(phi)
    if theta < 1e-6:
        v = np.eye(3) + .5 * omega + (1 / 6) * omega @ omega
    else:
        v = (np.eye(3) + (1 - np.cos(theta)) / theta**2 * omega
             + (theta - np.sin(theta)) / theta**3 * omega @ omega)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(phi).as_matrix()
    transform[:3, 3] = v @ rho
    return transform


def log_se3(transform: np.ndarray) -> np.ndarray:
    """SE(3) logarithm in [translation, rotation] ordering."""
    transform = np.asarray(transform, dtype=float)
    phi = Rotation.from_matrix(transform[:3, :3]).as_rotvec()
    theta = np.linalg.norm(phi)
    omega = _skew(phi)
    if theta < 1e-6:
        inverse_v = np.eye(3) - .5 * omega + (1 / 12) * omega @ omega
    else:
        half = theta / 2
        coefficient = (1 - half / np.tan(half)) / theta**2
        inverse_v = np.eye(3) - .5 * omega + coefficient * omega @ omega
    return np.r_[inverse_v @ transform[:3, 3], phi]


def _validate_pose(pose: np.ndarray, label: str) -> np.ndarray:
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{label} must be a finite 4x4 matrix")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError(f"{label} has an invalid homogeneous row")
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError(f"{label} rotation is not orthonormal")
    if np.linalg.det(pose[:3, :3]) < 0:
        raise ValueError(f"{label} rotation has negative determinant")
    return pose


def welsch(squared_error: float, theta: float) -> float:
    """Paper Eq. 4: rho(e; theta) = theta * (1 - exp(-e/theta))."""
    return float(-theta * np.expm1(-squared_error / theta))


@dataclass(frozen=True)
class OptimizerConfig:
    max_iterations: int = 5
    damping: float = .02
    log_theta_visual: float = -6.5
    log_theta_tactile: float = 0.0
    weight_visual: float = 1.0
    weight_tactile: float = 1.0
    weight_penetration: float = 1.0
    difference_step: float = 1e-5
    tolerance: float = 1e-9

    @classmethod
    def simulation(cls, **overrides) -> "OptimizerConfig":
        values = dict(max_iterations=5, damping=.02, log_theta_visual=-6.5,
                      log_theta_tactile=0.0)
        values.update(overrides)
        return cls(**values)

    @classmethod
    def real_world(cls, **overrides) -> "OptimizerConfig":
        values = dict(max_iterations=2, damping=.02, log_theta_visual=-5.0,
                      log_theta_tactile=-7.5)
        values.update(overrides)
        return cls(**values)

    def __post_init__(self) -> None:
        if not np.isfinite([
            self.damping, self.difference_step, self.tolerance,
            self.log_theta_visual, self.log_theta_tactile,
            self.weight_visual, self.weight_tactile, self.weight_penetration,
        ]).all():
            raise ValueError("Optimizer parameters must be finite")
        if self.max_iterations < 1 or self.damping <= 0 or self.difference_step <= 0:
            raise ValueError("Iterations, damping and difference step must be positive")
        if min(self.weight_visual, self.weight_tactile, self.weight_penetration) < 0:
            raise ValueError("Factor weights cannot be negative")


@dataclass(frozen=True)
class OptimizationResult:
    pose: np.ndarray
    initial_cost: float
    final_cost: float
    iterations: int
    converged: bool


class PoseOptimizer:
    def __init__(self, sdf, config: OptimizerConfig | None = None):
        self.sdf = sdf
        self.config = config or OptimizerConfig.simulation()

    @staticmethod
    def _inputs(contacts, pad_points_frame: Sequence[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        contacts = np.asarray(contacts)
        pads = [np.asarray(points, dtype=float) for points in pad_points_frame]
        if contacts.shape != (len(pads),) or not len(pads):
            raise ValueError("Need one binary contact per nonempty pad")
        if np.any((contacts != 0) & (contacts != 1)):
            raise ValueError("Contacts must be binary")
        if any(points.ndim != 2 or points.shape[1] != 3 or not len(points)
               or not np.isfinite(points).all() for points in pads):
            raise ValueError("Each pad must be a nonempty finite (N,3) array")
        return contacts.astype(int), pads

    def factor_residuals(
        self, pose: np.ndarray, visual_pose: np.ndarray,
        contacts: np.ndarray, pad_points_frame: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return visual 6-vector, tactile K-vector, penetration K-vector."""
        pose = _validate_pose(pose, "pose")
        visual_pose = _validate_pose(visual_pose, "visual_pose")
        contacts, pads = self._inputs(contacts, pad_points_frame)
        inverse = np.linalg.inv(pose)
        visual = log_se3(inverse @ visual_pose)
        tactile = np.empty(len(pads), dtype=float)
        penetration = np.empty(len(pads), dtype=float)
        for k, points in enumerate(pads):
            distances = np.asarray(self.sdf.query(transform_points(inverse, points)), dtype=float)
            if distances.shape != (len(points),) or not np.isfinite(distances).all():
                raise ValueError("SDF query returned invalid distances")
            distance = float(np.min(distances))
            tactile[k] = contacts[k] * max(0.0, distance)
            penetration[k] = min(0.0, distance)
        return visual, tactile, penetration

    def objective(self, pose, visual_pose, contacts, pad_points_frame) -> float:
        visual, tactile, penetration = self.factor_residuals(
            pose, visual_pose, contacts, pad_points_frame
        )
        cfg = self.config
        theta_visual = math.exp(cfg.log_theta_visual)
        theta_tactile = math.exp(cfg.log_theta_tactile)
        visual_cost = welsch(cfg.weight_visual * float(visual @ visual), theta_visual)
        tactile_cost = sum(welsch(cfg.weight_tactile * value**2, theta_tactile)
                           for value in tactile)
        penetration_cost = cfg.weight_penetration * float(penetration @ penetration)
        return .5 * (visual_cost + tactile_cost + penetration_cost)

    def _raw_residual(self, pose, visual_pose, contacts, pads) -> np.ndarray:
        visual, tactile, penetration = self.factor_residuals(pose, visual_pose, contacts, pads)
        return np.r_[visual, tactile, penetration]

    def _irls_scale(self, residual: np.ndarray, pad_count: int) -> np.ndarray:
        """Freeze robust weights at the current iterate for one LM linearization."""
        cfg = self.config
        visual = residual[:6]
        tactile = residual[6:6 + pad_count]
        visual_e = cfg.weight_visual * float(visual @ visual)
        visual_scale = math.sqrt(cfg.weight_visual * math.exp(-visual_e / math.exp(cfg.log_theta_visual)))
        tactile_scales = np.sqrt(cfg.weight_tactile * np.exp(
            -cfg.weight_tactile * tactile**2 / math.exp(cfg.log_theta_tactile)
        ))
        return np.r_[np.full(6, visual_scale), tactile_scales,
                     np.full(pad_count, math.sqrt(cfg.weight_penetration))]

    def optimize(
        self, visual_pose: np.ndarray, contacts: np.ndarray,
        pad_points_frame: Sequence[np.ndarray], initial_pose: np.ndarray | None = None,
    ) -> OptimizationResult:
        visual_pose = _validate_pose(visual_pose, "visual_pose")
        contacts, pads = self._inputs(contacts, pad_points_frame)
        pose = visual_pose.copy() if initial_pose is None else _validate_pose(initial_pose, "initial_pose").copy()
        cfg = self.config
        start_cost = self.objective(pose, visual_pose, contacts, pads)
        cost = start_cost
        converged = False
        iterations = 0
        damping = cfg.damping
        for iterations in range(1, cfg.max_iterations + 1):
            raw = self._raw_residual(pose, visual_pose, contacts, pads)
            scale = self._irls_scale(raw, len(pads))
            residual = scale * raw
            jacobian = np.empty((len(residual), 6), dtype=float)
            for column in range(6):
                delta = np.zeros(6)
                delta[column] = cfg.difference_step
                plus = self._raw_residual(exp_se3(delta) @ pose, visual_pose, contacts, pads)
                minus = self._raw_residual(exp_se3(-delta) @ pose, visual_pose, contacts, pads)
                jacobian[:, column] = scale * (plus - minus) / (2 * cfg.difference_step)
            normal = jacobian.T @ jacobian + damping * np.eye(6)
            gradient = jacobian.T @ residual
            try:
                step = -np.linalg.solve(normal, gradient)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(step).all():
                break
            candidate = exp_se3(step) @ pose
            candidate_cost = self.objective(candidate, visual_pose, contacts, pads)
            if candidate_cost < cost:
                improvement = cost - candidate_cost
                pose, cost = candidate, candidate_cost
                damping = max(damping / 2, 1e-9)
                if np.linalg.norm(step) < cfg.tolerance or improvement < cfg.tolerance:
                    converged = True
                    break
            else:
                damping *= 4
                if np.linalg.norm(step) < cfg.tolerance:
                    converged = True
                    break
        return OptimizationResult(pose, start_cost, cost, iterations, converged)
