"""
视觉 6D 位姿观测仿真。

模拟 FoundationPose / 位姿估计器接口：
  - 高斯平移/旋转噪声
  - 基于夹爪遮挡比例的丢弃 (dropout)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues：ω ∈ R^3 → SO(3)。"""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3) + _skew(w)
    k = w / theta
    K = _skew(k)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def _se3_from_noise(t_noise: np.ndarray, r_noise: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _so3_exp(r_noise)
    T[:3, 3] = t_noise
    return T


@dataclass
class VisionObservation:
    """单帧视觉观测。"""

    pose: Optional[np.ndarray]  # (4, 4)，dropout 时为 None
    valid: bool
    occlusion_ratio: float
    translation_noise: np.ndarray
    rotation_noise: np.ndarray


class VisionPoseSimulator:
    """
    模拟带噪声与遮挡丢弃的视觉位姿估计器。

    Args:
        translation_noise_std: 平移噪声标准差 (m)
        rotation_noise_std: 旋转噪声标准差 (rad)
        occlusion_dropout_threshold: 遮挡比例超过该值则丢弃观测
    """

    def __init__(
        self,
        translation_noise_std: float = 0.005,
        rotation_noise_std: float = 0.03,
        occlusion_dropout_threshold: float = 0.60,
        seed: Optional[int] = None,
    ) -> None:
        self.t_std = translation_noise_std
        self.r_std = rotation_noise_std
        self.occ_thresh = occlusion_dropout_threshold
        self.rng = np.random.default_rng(seed)

    def estimate_occlusion_ratio(
        self,
        object_pose: np.ndarray,
        T_pad_left: np.ndarray,
        T_pad_right: np.ndarray,
        object_radius: float = 0.05,
    ) -> float:
        """
        启发式遮挡估计：腕部旋转时两指相对物体投影重叠增大。

        用指垫中心与物体中心的平面距离近似；距离越近遮挡越大。
        返回 ∈ [0, 1]。
        """
        obj_c = object_pose[:3, 3]
        left_c = T_pad_left[:3, 3]
        right_c = T_pad_right[:3, 3]
        # 在相机大致朝向 (-x) 的投影平面上用 yz 距离
        d_l = np.linalg.norm((left_c - obj_c)[[1, 2]])
        d_r = np.linalg.norm((right_c - obj_c)[[1, 2]])
        # 指垫越靠近物体轴线 → 遮挡越高
        occ_l = np.clip(1.0 - d_l / (object_radius + 0.03), 0.0, 1.0)
        occ_r = np.clip(1.0 - d_r / (object_radius + 0.03), 0.0, 1.0)
        # 两指遮挡取并（近似）
        return float(np.clip(occ_l + occ_r - occ_l * occ_r, 0.0, 1.0))

    def observe(
        self,
        object_pose_gt: np.ndarray,
        T_pad_left: np.ndarray,
        T_pad_right: np.ndarray,
        occlusion_ratio: Optional[float] = None,
        object_radius: float = 0.05,
    ) -> VisionObservation:
        """
        生成带噪声的视觉位姿；若遮挡过大则 valid=False。
        """
        if occlusion_ratio is None:
            occlusion_ratio = self.estimate_occlusion_ratio(
                object_pose_gt, T_pad_left, T_pad_right, object_radius,
            )

        t_noise = self.rng.normal(0.0, self.t_std, size=3)
        r_noise = self.rng.normal(0.0, self.r_std, size=3)

        if occlusion_ratio >= self.occ_thresh:
            return VisionObservation(
                pose=None,
                valid=False,
                occlusion_ratio=occlusion_ratio,
                translation_noise=t_noise,
                rotation_noise=r_noise,
            )

        # ζ = ξ_gt ⊞ noise  （左乘扰动）
        T_noise = _se3_from_noise(t_noise, r_noise)
        zeta = T_noise @ object_pose_gt
        return VisionObservation(
            pose=zeta,
            valid=True,
            occlusion_ratio=occlusion_ratio,
            translation_noise=t_noise,
            rotation_noise=r_noise,
        )

    def set_noise(
        self,
        translation_noise_std: Optional[float] = None,
        rotation_noise_std: Optional[float] = None,
    ) -> None:
        if translation_noise_std is not None:
            self.t_std = translation_noise_std
        if rotation_noise_std is not None:
            self.r_std = rotation_noise_std
