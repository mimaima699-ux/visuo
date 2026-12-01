"""
Franka (FER/Panda) 解析正运动学 + 阻尼最小二乘 IK（官方 Craig 修正 DH 参数）。

TCP = 法兰 → 绕 z 转 -45° → 沿 z 0.1034m（双指垫中点附近）。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# (a, d, alpha)，theta = q_i
_DH = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
)
_FLANGE_D = 0.107
_TCP_D = 0.1034
Q_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def _mdh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def fk_tcp(q: Sequence[float]) -> np.ndarray:
    """基座系下 TCP 4x4 位姿。"""
    T = np.eye(4)
    for (a, d, alpha), qi in zip(_DH, q[:7]):
        T = T @ _mdh(a, d, alpha, float(qi))
    T = T @ _mdh(0.0, _FLANGE_D, 0.0, 0.0)
    T = T @ _mdh(0.0, 0.0, 0.0, -np.pi / 4)
    T = T @ _mdh(0.0, _TCP_D, 0.0, 0.0)
    return T


def fk_joint_origins(q: Sequence[float]) -> np.ndarray:
    """基座系下关节 1..7 坐标系原点与法兰原点 (8, 3)。"""
    T = np.eye(4)
    out = []
    for (a, d, alpha), qi in zip(_DH, q[:7]):
        T = T @ _mdh(a, d, alpha, float(qi))
        out.append(T[:3, 3].copy())
    out.append((T @ _mdh(0.0, _FLANGE_D, 0.0, 0.0))[:3, 3])
    return np.asarray(out)


def _pose_error(T: np.ndarray, T_d: np.ndarray) -> np.ndarray:
    dp = T_d[:3, 3] - T[:3, 3]
    R, Rd = T[:3, :3], T_d[:3, :3]
    dr = 0.5 * np.cross(R.T, Rd.T).sum(axis=0)
    return np.concatenate([dp, dr])


def ik_tcp(
    T_target: np.ndarray,
    q_init: Sequence[float],
    iters: int = 200,
    damping: float = 1e-3,
    tol: float = 1e-5,
) -> Optional[np.ndarray]:
    """几何雅可比 + 阻尼最小二乘；收敛返回 7 维关节角，否则 None。"""
    q = np.asarray(q_init, dtype=np.float64)[:7].copy()
    for _ in range(iters):
        T, J = _fk_jacobian(q)
        e = _pose_error(T, T_target)
        if np.linalg.norm(e) < tol:
            return q
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
        q = np.clip(q + dq, Q_LOWER, Q_UPPER)
    return q if np.linalg.norm(_pose_error(fk_tcp(q), T_target)) < 1e-3 else None


def _fk_jacobian(q: Sequence[float]):
    """TCP 位姿与基座系几何雅可比 (6×7)；改进 DH 下关节 i 绕第 i 系 z 轴转动。"""
    T = np.eye(4)
    z_axes, origins = [], []
    for (a, d, alpha), qi in zip(_DH, q[:7]):
        T = T @ _mdh(a, d, alpha, float(qi))
        z_axes.append(T[:3, 2].copy())
        origins.append(T[:3, 3].copy())
    T = T @ _mdh(0.0, _FLANGE_D, 0.0, 0.0) @ _mdh(0.0, 0.0, 0.0, -np.pi / 4) @ _mdh(0.0, _TCP_D, 0.0, 0.0)
    p = T[:3, 3]
    Z = np.asarray(z_axes)
    J = np.vstack([np.cross(Z, p - np.asarray(origins)).T, Z.T])
    return T, J


def offset_tcp(q: Sequence[float], dp_base: Sequence[float]) -> Optional[np.ndarray]:
    """TCP 姿态不变、基座系平移 dp 后的关节解。"""
    T = fk_tcp(q)
    T[:3, 3] = T[:3, 3] + np.asarray(dp_base, dtype=np.float64)
    return ik_tcp(T, q)
