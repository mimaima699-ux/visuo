"""
触觉观测仿真封装。

将 PandaEnv 接触点映射为 Mack 因子图所需的 (p_c, y) 对。
也可在无物理引擎时用 SDF 穿透深度合成伪触觉。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from env.tactile_sensor import PaxiniPX6AXSensor, stack_readings
from estimator.sdf_utils import ObjectSDF


class TactileObservationSimulator:
    """
    触觉观测接口。

    mode:
      - "physics": 从仿真接触点读取（默认）
      - "sdf_synthetic": 用物体 SDF 与触元距离合成（无接触引擎时的调试模式）
    """

    def __init__(
        self,
        sensors: Dict[str, PaxiniPX6AXSensor],
        mode: str = "physics",
        force_threshold: float = 0.05,
        sdf_contact_threshold: float = 0.002,
    ) -> None:
        self.sensors = sensors
        self.mode = mode
        self.force_threshold = force_threshold
        self.sdf_contact_threshold = sdf_contact_threshold

    def from_env_observations(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """直接使用 PandaEnv.get_observations() 中的触觉堆叠结果。"""
        stacked = obs["tactile_stacked"]
        return {
            "points_world": stacked["points_world"],
            "activations": stacked["activations"],
            "forces": stacked["forces"],
            "mask": stacked["mask"],
        }

    def synthesize_from_sdf(
        self,
        object_pose: np.ndarray,
        pad_poses: Dict[str, np.ndarray],
        sdf: ObjectSDF,
    ) -> Dict[str, np.ndarray]:
        """
        无物理接触时：若触元在物体系中 SDF < 阈值，则视为接触。

        φ < sdf_contact_threshold → 激活（含轻微穿透与贴合）。
        """
        T_wo = object_pose
        T_ow = np.linalg.inv(T_wo)
        all_pts = []
        all_act = []
        all_force = []

        for side, sensor in self.sensors.items():
            T_wp = pad_poses[side]
            pts_w = sensor.taxel_points_world(T_wp)
            # 物体系
            pts_h = np.concatenate([pts_w, np.ones((len(pts_w), 1))], axis=1)
            pts_o = (T_ow @ pts_h.T).T[:, :3]
            phi = sdf.query_numpy(pts_o)
            # 接触：接近表面或略微穿透
            act = (phi < self.sdf_contact_threshold).astype(np.float64)
            # 用力近似：穿透深度
            force = np.clip(-phi, 0.0, 0.05) * 100.0  # 粗略映射到牛顿量级
            all_pts.append(pts_w)
            all_act.append(act)
            all_force.append(force)

        return {
            "points_world": np.concatenate(all_pts, axis=0),
            "activations": np.concatenate(all_act, axis=0),
            "forces": np.concatenate(all_force, axis=0),
            "mask": np.concatenate(all_act, axis=0) > 0,
        }

    def get(
        self,
        obs: Optional[Dict[str, Any]] = None,
        object_pose: Optional[np.ndarray] = None,
        pad_poses: Optional[Dict[str, np.ndarray]] = None,
        sdf: Optional[ObjectSDF] = None,
    ) -> Dict[str, np.ndarray]:
        if self.mode == "physics":
            if obs is None:
                raise ValueError("physics 模式需要 env observations")
            return self.from_env_observations(obs)
        if object_pose is None or pad_poses is None or sdf is None:
            raise ValueError("sdf_synthetic 模式需要 object_pose / pad_poses / sdf")
        return self.synthesize_from_sdf(object_pose, pad_poses, sdf)
