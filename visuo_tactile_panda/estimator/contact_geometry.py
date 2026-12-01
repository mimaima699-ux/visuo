"""
无物体模型先验的多帧二值接触建图。

在基座系累积激活触元位置，并用 PCA 实时估计局部几何坐标系位姿。
物体默认刚体、位姿固定 —— 各帧接触点落在同一静止表面上。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ContactGeometryMap:
    """基座系局部表面点云 + 实时局部位姿。"""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    frame_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    voxel_size: float = 0.0015  # 体素下采样，抑制重复触元
    _pose: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    _initialized: bool = False

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def pose(self) -> np.ndarray:
        """局部几何坐标系相对基座的 4x4 位姿（质心 + PCA 主轴）。"""
        return self._pose.copy()

    def clear(self) -> None:
        self.points = np.zeros((0, 3), dtype=np.float64)
        self.normals = np.zeros((0, 3), dtype=np.float64)
        self.frame_ids = np.zeros((0,), dtype=np.int32)
        self._pose = np.eye(4, dtype=np.float64)
        self._initialized = False

    def integrate(
        self,
        points_base: np.ndarray,
        normals_base: Optional[np.ndarray] = None,
        frame_id: int = 0,
    ) -> Dict[str, float]:
        """
        融合一帧接触点（已在基座系）。

        Returns:
            本帧新增点数、总点数、位姿平移等统计。
        """
        pts = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
        if pts.size == 0:
            return {"added": 0, "total": self.num_points}

        if normals_base is None:
            nrm = np.zeros_like(pts)
        else:
            nrm = np.asarray(normals_base, dtype=np.float64).reshape(-1, 3)
            if nrm.shape[0] != pts.shape[0]:
                nrm = np.zeros_like(pts)

        if self.num_points == 0:
            kept = pts
            kept_n = nrm
            kept_f = np.full(len(pts), frame_id, dtype=np.int32)
        else:
            # 体素去重：相对已有点云过近则丢弃
            dists = np.linalg.norm(pts[:, None, :] - self.points[None, :, :], axis=2)
            novel = dists.min(axis=1) > self.voxel_size
            kept = pts[novel]
            kept_n = nrm[novel]
            kept_f = np.full(int(novel.sum()), frame_id, dtype=np.int32)

        if len(kept) > 0:
            self.points = np.vstack([self.points, kept]) if self.num_points else kept
            self.normals = np.vstack([self.normals, kept_n]) if self.normals.shape[0] else kept_n
            self.frame_ids = np.concatenate([self.frame_ids, kept_f]) if self.frame_ids.size else kept_f

        self._pose = estimate_local_frame_pca(self.points, self.normals)
        self._initialized = self.num_points >= 3
        return {
            "added": float(len(kept)),
            "total": float(self.num_points),
            "pose_ready": float(self._initialized),
        }


def estimate_local_frame_pca(
    points: np.ndarray,
    normals: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    由点云估计局部坐标系：原点=质心，轴=PCA 主方向。

    若提供法向，用平均法向校正 Z 轴朝向（指向外侧）。
    """
    T = np.eye(4, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return T
    c = pts.mean(axis=0)
    T[:3, 3] = c
    if pts.shape[0] < 3:
        return T

    X = pts - c
    # 协方差 PCA
    cov = (X.T @ X) / max(len(pts) - 1, 1)
    w, V = np.linalg.eigh(cov)
    # 特征值升序：最小方差 ≈ 法向方向
    order = np.argsort(w)
    z = V[:, order[0]]
    x = V[:, order[2]]
    y = np.cross(z, x)
    y = y / (np.linalg.norm(y) + 1e-12)
    x = np.cross(y, z)
    x = x / (np.linalg.norm(x) + 1e-12)
    z = z / (np.linalg.norm(z) + 1e-12)

    if normals is not None and len(normals) == len(pts):
        n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        valid = np.linalg.norm(n, axis=1) > 1e-9
        if valid.any():
            n_mean = n[valid].mean(axis=0)
            n_mean = n_mean / (np.linalg.norm(n_mean) + 1e-12)
            if float(np.dot(z, n_mean)) < 0:
                z = -z
                x = -x

    # 保证右手系
    if float(np.dot(np.cross(x, y), z)) < 0:
        y = -y

    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    return T


def extract_active_contacts(
    points_world: np.ndarray,
    mask: np.ndarray,
    pad_poses: Optional[Dict[str, np.ndarray]] = None,
    pad_names: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从堆叠触觉读数提取激活触元位置与垫法向（基座/世界系）。

    垫局部系 y 为法向；世界系法向 = R @ [0, sign, 0]。
    """
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    active = pts[m]
    normals = np.zeros_like(active)

    if pad_poses is not None and pad_names is not None and active.shape[0] > 0:
        names = np.asarray(pad_names).reshape(-1)[m]
        for i, name in enumerate(names):
            side = str(name)
            T = pad_poses.get(side)
            if T is None:
                continue
            # left inward_normal_sign=-1 → 局部 -y；right → +y
            sign = -1.0 if side == "left" else 1.0
            n_local = np.array([0.0, sign, 0.0], dtype=np.float64)
            normals[i] = T[:3, :3] @ n_local
    return active, normals
