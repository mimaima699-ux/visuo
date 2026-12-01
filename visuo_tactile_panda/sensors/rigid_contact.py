"""
刚性指垫–刚性物体的二值接触模型（仿真信号生成用）。

刚性平面垫压在刚性曲面上只会在最深处形成线/点接触，而不是整片贴合：
  1. 计算每个触元到物体表面的有符号距离 φ（外正内负）
  2. 垫与物体未接触（min φ > touch_tol）→ 全 0
  3. 接触时只激活 φ ≤ min φ + band 的触元（band ≈ 触元分辨的压入深度）

例：r=33mm 圆柱、band=0.1mm → 接触带宽 2·sqrt(2·r·band) ≈ 5mm，即 20×20 阵列中约 5 列。
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def primitive_sdf(points_obj: np.ndarray, primitive: Dict[str, Any]) -> np.ndarray:
    """物体系下点到基元表面的有符号距离（外正内负）。"""
    p = np.asarray(points_obj, dtype=np.float64).reshape(-1, 3)
    kind = primitive["type"]
    if kind == "cylinder":
        r = float(primitive["radius"])
        h = float(primitive["height"])
        dr = np.linalg.norm(p[:, :2], axis=1) - r
        dz = np.abs(p[:, 2]) - 0.5 * h
        outside = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
        inside = np.minimum(np.maximum(dr, dz), 0.0)
        return outside + inside
    if kind == "sphere":
        return np.linalg.norm(p, axis=1) - float(primitive["radius"])
    half = 0.5 * np.asarray(primitive["size"], dtype=np.float64)
    q = np.abs(p) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def rigid_contact_activation(
    sdf: np.ndarray,
    touch_tol: float = 3e-4,
    band: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    """
    Returns:
        (bool 激活, 该垫最小有符号距离 min φ)
    """
    phi = np.asarray(sdf, dtype=np.float64).reshape(-1)
    if phi.size == 0:
        return np.zeros(0, dtype=bool), float("inf")
    d_min = float(phi.min())
    if d_min > touch_tol:
        return np.zeros_like(phi, dtype=bool), d_min
    return phi <= d_min + band, d_min
