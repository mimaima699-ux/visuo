"""
Paxini PX6AX GEN4 多轴触觉阵列的几何离散化与读数接口。

将矩形传感垫离散为触元 (taxel) 网格，并从物理引擎接触点映射得到
二值/强度接触观测 y_k。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PadGeometry:
    """单个指尖传感器垫几何参数（单位：米）。"""

    width: float = 0.022  # x 方向（横向）
    height: float = 0.036  # z 方向（沿指尖长度）
    thickness: float = 0.004  # y 方向（法向厚度）
    taxel_spacing: float = 0.002  # 触元间距
    # 垫坐标系：原点在垫中心；传感面朝向内侧（法向沿 -y 或 +y）
    inward_normal_sign: float = -1.0  # 左指内侧通常为 -y


@dataclass
class PaxiniReading:
    """一帧触觉读数。"""

    activations: np.ndarray  # (K,) 二值或强度 ∈ [0, 1]
    forces: np.ndarray  # (K,) 法向力估计 (N)
    contact_points_world: np.ndarray  # (K, 3) 世界系触元位置
    contact_mask: np.ndarray  # (K,) bool
    pad_name: str


@dataclass
class PaxiniPX6AXSensor:
    """
    Paxini PX6AX GEN4 传感器模型。

    职责：
      1. 在垫局部系生成触元三维网格点；
      2. 根据 FK 得到的垫位姿变换到世界系；
      3. 将物理引擎接触力映射到最近触元，输出 y ∈ R^K。
    """

    pad_name: str
    geometry: PadGeometry = field(default_factory=PadGeometry)
    force_threshold: float = 0.05
    binary: bool = True

    # 运行时缓存
    _taxel_local: np.ndarray = field(default=None, init=False, repr=False)
    _grid_shape: Tuple[int, int] = field(default=(0, 0), init=False, repr=False)

    def __post_init__(self) -> None:
        self._taxel_local, self._grid_shape = self._build_taxel_grid()

    # ------------------------------------------------------------------
    # 几何
    # ------------------------------------------------------------------
    def _build_taxel_grid(self) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        在垫局部坐标系生成触元中心点。

        局部系约定：
          - x: 垫宽方向
          - y: 法向（传感面位于 y = inward_normal_sign * thickness/2）
          - z: 垫高方向
        """
        g = self.geometry
        nx = max(1, int(round(g.width / g.taxel_spacing)))
        nz = max(1, int(round(g.height / g.taxel_spacing)))
        xs = np.linspace(-0.5 * g.width + 0.5 * g.taxel_spacing,
                         0.5 * g.width - 0.5 * g.taxel_spacing, nx)
        zs = np.linspace(-0.5 * g.height + 0.5 * g.taxel_spacing,
                         0.5 * g.height - 0.5 * g.taxel_spacing, nz)
        # 传感面：朝向内侧的表面
        y_surf = g.inward_normal_sign * (0.5 * g.thickness)
        xx, zz = np.meshgrid(xs, zs, indexing="xy")
        pts = np.stack(
            [xx.ravel(), np.full(xx.size, y_surf), zz.ravel()],
            axis=-1,
        ).astype(np.float64)
        return pts, (nz, nx)

    @property
    def num_taxels(self) -> int:
        return int(self._taxel_local.shape[0])

    @property
    def grid_shape(self) -> Tuple[int, int]:
        return self._grid_shape

    @property
    def taxel_points_local(self) -> np.ndarray:
        """(K, 3) 垫局部系触元坐标。"""
        return self._taxel_local.copy()

    def taxel_points_world(self, T_world_pad: np.ndarray) -> np.ndarray:
        """
        将触元变换到世界系。

        Args:
            T_world_pad: (4, 4) SE(3) 齐次变换
        Returns:
            (K, 3) 世界系坐标
        """
        R = T_world_pad[:3, :3]
        t = T_world_pad[:3, 3]
        return (self._taxel_local @ R.T) + t

    # ------------------------------------------------------------------
    # 读数映射
    # ------------------------------------------------------------------
    def map_contacts_to_taxels(
        self,
        T_world_pad: np.ndarray,
        contact_positions_world: Sequence[np.ndarray],
        contact_normals_world: Optional[Sequence[np.ndarray]] = None,
        contact_forces: Optional[Sequence[float]] = None,
        max_assoc_dist: float = 0.004,
    ) -> PaxiniReading:
        """
        将物理接触点关联到最近触元，生成观测。

        Args:
            T_world_pad: 垫在世界系的位姿
            contact_positions_world: 接触点列表
            contact_normals_world: 可选法向
            contact_forces: 可选法向力幅值
            max_assoc_dist: 关联距离阈值 (m)
        """
        K = self.num_taxels
        taxels_w = self.taxel_points_world(T_world_pad)
        forces = np.zeros(K, dtype=np.float64)

        if contact_positions_world:
            pts = np.asarray(contact_positions_world, dtype=np.float64).reshape(-1, 3)
            fvals = (
                np.asarray(contact_forces, dtype=np.float64).reshape(-1)
                if contact_forces is not None
                else np.ones(len(pts), dtype=np.float64)
            )
            # 每个接触点找最近触元并累加力
            for p, f in zip(pts, fvals):
                d = np.linalg.norm(taxels_w - p[None, :], axis=1)
                k = int(np.argmin(d))
                if d[k] <= max_assoc_dist:
                    forces[k] += float(f)

        if self.binary:
            activations = (forces >= self.force_threshold).astype(np.float64)
        else:
            # 软饱和到 [0, 1]
            activations = np.clip(forces / max(self.force_threshold * 10.0, 1e-6), 0.0, 1.0)

        mask = activations > 0.0
        return PaxiniReading(
            activations=activations,
            forces=forces,
            contact_points_world=taxels_w,
            contact_mask=mask,
            pad_name=self.pad_name,
        )

    def query_sdf_contact_candidates(
        self,
        T_world_pad: np.ndarray,
        activations: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        返回激活触元的世界系位置与对应激活值，供触觉因子使用。

        Returns:
            points (M, 3), weights (M,)
        """
        taxels_w = self.taxel_points_world(T_world_pad)
        mask = activations > 0.0
        return taxels_w[mask], activations[mask]


def build_dual_paxini_sensors(
    pad_size: Sequence[float] = (0.022, 0.036),
    thickness: float = 0.004,
    taxel_spacing: float = 0.002,
    force_threshold: float = 0.05,
    binary: bool = True,
) -> Dict[str, PaxiniPX6AXSensor]:
    """构建左右指双传感器。"""
    w, h = float(pad_size[0]), float(pad_size[1])
    left = PaxiniPX6AXSensor(
        pad_name="left",
        geometry=PadGeometry(
            width=w, height=h, thickness=thickness,
            taxel_spacing=taxel_spacing, inward_normal_sign=-1.0,
        ),
        force_threshold=force_threshold,
        binary=binary,
    )
    right = PaxiniPX6AXSensor(
        pad_name="right",
        geometry=PadGeometry(
            width=w, height=h, thickness=thickness,
            taxel_spacing=taxel_spacing, inward_normal_sign=+1.0,
        ),
        force_threshold=force_threshold,
        binary=binary,
    )
    return {"left": left, "right": right}


def stack_readings(readings: List[PaxiniReading]) -> Dict[str, np.ndarray]:
    """合并多垫读数为批处理友好的字典。"""
    return {
        "activations": np.concatenate([r.activations for r in readings], axis=0),
        "forces": np.concatenate([r.forces for r in readings], axis=0),
        "points_world": np.concatenate([r.contact_points_world for r in readings], axis=0),
        "mask": np.concatenate([r.contact_mask for r in readings], axis=0),
        "pad_names": np.array(
            sum([[r.pad_name] * len(r.activations) for r in readings], []),
            dtype=object,
        ),
    }
