"""
位姿评估指标：ADD / ADD-S。

ADD  : (1/|M|) Σ || (R x + t) - (R̂ x + t̂) ||
ADD-S: (1/|M|) Σ_x min_{x'∈M} || (R x + t) - (R̂ x' + t̂) ||
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def sample_model_points(
    primitive: Optional[dict] = None,
    mesh_points: Optional[np.ndarray] = None,
    n: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """从 mesh 点云或几何原语采样模型点。"""
    rng = np.random.default_rng(seed)
    if mesh_points is not None:
        idx = rng.choice(len(mesh_points), size=min(n, len(mesh_points)), replace=False)
        return mesh_points[idx]

    if primitive is None:
        # 默认单位立方体
        return rng.uniform(-0.05, 0.05, size=(n, 3))

    if primitive["type"] == "box":
        half = 0.5 * np.asarray(primitive["size"], dtype=np.float64)
        return rng.uniform(-half, half, size=(n, 3))
    if primitive["type"] == "cylinder":
        r = float(primitive["radius"])
        h = float(primitive["height"])
        # 表面 + 内部混合采样
        theta = rng.uniform(0, 2 * np.pi, n)
        rad = r * np.sqrt(rng.uniform(0, 1, n))
        z = rng.uniform(-0.5 * h, 0.5 * h, n)
        return np.stack([rad * np.cos(theta), rad * np.sin(theta), z], axis=-1)
    if primitive["type"] == "sphere":
        r = float(primitive["radius"])
        vec = rng.normal(size=(n, 3))
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
        rad = r * np.cbrt(rng.uniform(0, 1, n))
        return vec * rad[:, None]
    raise ValueError(f"未知 primitive: {primitive}")


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ pts.T).T + T[:3, 3]


def add(T_gt: np.ndarray, T_est: np.ndarray, model_points: np.ndarray) -> float:
    """Average Distance of Model Points（非对称物体）。"""
    p_gt = transform_points(T_gt, model_points)
    p_est = transform_points(T_est, model_points)
    return float(np.mean(np.linalg.norm(p_gt - p_est, axis=1)))


def add_s(T_gt: np.ndarray, T_est: np.ndarray, model_points: np.ndarray) -> float:
    """
    ADD-S：对对称物体，每个 GT 点匹配最近估计点。
    复杂度 O(N²)；N≈500 时足够快。
    """
    p_gt = transform_points(T_gt, model_points)
    p_est = transform_points(T_est, model_points)
    # (N, N) 距离
    d = np.linalg.norm(p_gt[:, None, :] - p_est[None, :, :], axis=-1)
    return float(np.mean(np.min(d, axis=1)))


def compute_pose_error_metrics(
    T_gt: np.ndarray,
    T_est: np.ndarray,
    model_points: np.ndarray,
    symmetric: bool = False,
) -> Dict[str, float]:
    """返回 ADD、ADD-S、平移/旋转误差。"""
    add_val = add(T_gt, T_est, model_points)
    adds_val = add_s(T_gt, T_est, model_points) if symmetric else add_val

    t_err = float(np.linalg.norm(T_gt[:3, 3] - T_est[:3, 3]))
    R_err = T_gt[:3, :3].T @ T_est[:3, :3]
    cos_theta = np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0)
    rot_err = float(np.arccos(cos_theta))

    return {
        "ADD": add_val,
        "ADD_S": adds_val,
        "metric": adds_val if symmetric else add_val,
        "trans_err": t_err,
        "rot_err_rad": rot_err,
        "rot_err_deg": rot_err * 180.0 / np.pi,
    }


def auc_below_threshold(errors: np.ndarray, max_threshold: float = 0.1, n: int = 100) -> float:
    """
    ADD(-S) 曲线下面积（归一化到 [0,1]），阈值从 0 到 max_threshold。
    """
    thresholds = np.linspace(0, max_threshold, n)
    recalls = [(errors < th).mean() for th in thresholds]
    return float(np.trapz(recalls, thresholds) / max_threshold)
