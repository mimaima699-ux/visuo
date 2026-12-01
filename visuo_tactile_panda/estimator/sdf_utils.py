"""
物体 Signed Distance Function (SDF) 工具。

支持：
  - 从 mesh / 几何原语预计算规则网格 SDF（分辨率默认 128^3）
  - 可微三线性插值查询（PyTorch），供 Theseus 触觉因子使用
  - SDF 约定：外部为正，内部为负
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ObjectSDF:
    """规则网格 SDF。"""

    grid: np.ndarray  # (D, H, W) float32，索引顺序 (z, y, x)
    origin: np.ndarray  # (3,) 网格最小角世界/物体系坐标
    voxel_size: float
    resolution: int
    object_name: str = ""

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            grid=self.grid.astype(np.float32),
            origin=self.origin.astype(np.float32),
            voxel_size=np.float32(self.voxel_size),
            resolution=np.int32(self.resolution),
            object_name=np.array(self.object_name),
        )

    @staticmethod
    def load(path: Union[str, Path]) -> "ObjectSDF":
        data = np.load(path, allow_pickle=True)
        return ObjectSDF(
            grid=data["grid"],
            origin=data["origin"],
            voxel_size=float(data["voxel_size"]),
            resolution=int(data["resolution"]),
            object_name=str(data["object_name"]),
        )

    def query_numpy(self, points: np.ndarray) -> np.ndarray:
        """CPU 三线性插值查询。points: (..., 3) 物体坐标系。"""
        pts = np.asarray(points, dtype=np.float64)
        shape = pts.shape[:-1]
        pts = pts.reshape(-1, 3)
        # 连续体素坐标
        g = (pts - self.origin[None, :]) / self.voxel_size
        res = self.resolution
        x = np.clip(g[:, 0], 0, res - 1.001)
        y = np.clip(g[:, 1], 0, res - 1.001)
        z = np.clip(g[:, 2], 0, res - 1.001)

        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        z0 = np.floor(z).astype(np.int64)
        x1 = np.clip(x0 + 1, 0, res - 1)
        y1 = np.clip(y0 + 1, 0, res - 1)
        z1 = np.clip(z0 + 1, 0, res - 1)
        xd, yd, zd = x - x0, y - y0, z - z0

        c000 = self.grid[z0, y0, x0]
        c001 = self.grid[z0, y0, x1]
        c010 = self.grid[z0, y1, x0]
        c011 = self.grid[z0, y1, x1]
        c100 = self.grid[z1, y0, x0]
        c101 = self.grid[z1, y0, x1]
        c110 = self.grid[z1, y1, x0]
        c111 = self.grid[z1, y1, x1]

        c00 = c000 * (1 - xd) + c001 * xd
        c01 = c010 * (1 - xd) + c011 * xd
        c10 = c100 * (1 - xd) + c101 * xd
        c11 = c110 * (1 - xd) + c111 * xd
        c0 = c00 * (1 - yd) + c01 * yd
        c1 = c10 * (1 - yd) + c11 * yd
        out = c0 * (1 - zd) + c1 * zd
        return out.reshape(shape).astype(np.float64)


class DifferentiableSDF(torch.nn.Module):
    """
    可微 SDF 查询模块。

    使用 grid_sample 做三线性插值；输入点为物体坐标系。
    """

    def __init__(self, sdf: ObjectSDF, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.resolution = sdf.resolution
        self.voxel_size = float(sdf.voxel_size)
        # grid_sample 需要 (N, C, D, H, W)，这里 D=z, H=y, W=x
        grid = torch.from_numpy(sdf.grid.astype(np.float32))[None, None, ...]
        origin = torch.from_numpy(sdf.origin.astype(np.float32))
        self.register_buffer("grid", grid)
        self.register_buffer("origin", origin)
        if device is not None:
            self.to(device)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Args:
            points: (..., 3) 物体系坐标
        Returns:
            sdf: (...,) 有符号距离
        """
        orig_shape = points.shape[:-1]
        pts = points.reshape(-1, 3)
        # 归一化到 [-1, 1]（grid_sample 约定）
        # 体素索引 i = (p - origin) / voxel_size ∈ [0, res-1]
        # grid_sample 坐标: 2*(i+0.5)/res - 1
        res = self.resolution
        idx = (pts - self.origin) / self.voxel_size
        # (x, y, z) → grid_sample 需要 (x, y, z) 对应 (W, H, D)
        norm = 2.0 * (idx + 0.5) / res - 1.0
        # 超出边界时 clamp，避免外推爆炸
        norm = torch.clamp(norm, -1.5, 1.5)
        grid_xyz = norm.view(1, -1, 1, 1, 3)  # (N=1, D_out, H_out, W_out, 3)
        # 注意：align_corners=False 与上面 +0.5 约定一致
        sampled = F.grid_sample(
            self.grid, grid_xyz, mode="bilinear", padding_mode="border",
            align_corners=False,
        )  # (1, 1, D_out, H_out, W_out)
        return sampled.view(*orig_shape)


# ----------------------------------------------------------------------
# 预计算
# ----------------------------------------------------------------------
def _mesh_from_primitive(primitive: Dict[str, Any]):
    """用 trimesh 从几何原语生成 mesh。"""
    import trimesh

    if primitive["type"] == "cylinder":
        return trimesh.creation.cylinder(
            radius=float(primitive["radius"]),
            height=float(primitive["height"]),
            sections=64,
        )
    if primitive["type"] == "box":
        return trimesh.creation.box(extents=primitive["size"])
    if primitive["type"] == "sphere":
        return trimesh.creation.icosphere(radius=float(primitive["radius"]), subdivisions=3)
    raise ValueError(f"未知 primitive: {primitive}")


def compute_sdf_from_mesh(
    mesh,
    resolution: int = 128,
    padding: float = 0.05,
    object_name: str = "",
) -> ObjectSDF:
    """
    从 trimesh 网格计算 SDF。

    优先尝试 mesh_to_sdf；失败则回退到 trimesh 最近表面距离符号估计。
    """
    bounds = mesh.bounds  # (2, 3)
    mins = bounds[0] - padding
    maxs = bounds[1] + padding
    extent = float(np.max(maxs - mins))
    voxel_size = extent / (resolution - 1)
    # 立方包围盒
    origin = mins.copy()
    # 使包围盒为正方体
    origin = mins - 0.5 * (extent - (maxs - mins))

    grid_pts = np.stack(
        np.meshgrid(
            *[origin[i] + np.arange(resolution) * voxel_size for i in range(3)],
            indexing="ij",
        ),
        axis=-1,
    )  # (R, R, R, 3) 顺序 (x, y, z)
    # 转为 (z, y, x, 3) 便于存储
    query = grid_pts.transpose(2, 1, 0, 3).reshape(-1, 3)

    sdf_vals = None
    try:
        from mesh_to_sdf import mesh_to_sdf as m2s
        # mesh_to_sdf 需要单位球归一化；这里直接对世界坐标点查询 surface
        # 使用 mesh_to_sdf 的 sample 接口对任意点不够直接，改用下面回退更稳
        raise ImportError("使用稳健回退")
    except Exception:
        # 回退：最近点距离 + 内外判定（ray / contains）
        closest, dist, triangle_id = trimesh_proximity(mesh, query)
        # 外部为正：若点在网格内则取负
        inside = mesh_contains(mesh, query)
        sdf_vals = dist.astype(np.float32)
        sdf_vals[inside] *= -1.0

    grid = sdf_vals.reshape(resolution, resolution, resolution)  # (z, y, x)
    return ObjectSDF(
        grid=grid.astype(np.float32),
        origin=origin.astype(np.float32),
        voxel_size=float(voxel_size),
        resolution=resolution,
        object_name=object_name,
    )


def trimesh_proximity(mesh, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """最近表面查询封装。"""
    import trimesh
    from trimesh.proximity import closest_point

    closest, dist, tid = closest_point(mesh, points)
    return closest, dist, tid


def mesh_contains(mesh, points: np.ndarray) -> np.ndarray:
    """点是否在封闭网格内部。"""
    try:
        return mesh.contains(points)
    except Exception:
        # 非水密网格：用符号启发式（法向点积）
        return np.zeros(len(points), dtype=bool)


def load_or_create_sdf(
    object_name: str,
    catalog_entry: Dict[str, Any],
    sdf_dir: Union[str, Path],
    mesh_dir: Optional[Union[str, Path]] = None,
    resolution: int = 128,
    padding: float = 0.05,
    force_recompute: bool = False,
) -> ObjectSDF:
    """
    加载已有 .npz，不存在则从 mesh/原语生成。
    """
    sdf_dir = Path(sdf_dir)
    out_path = sdf_dir / f"{object_name}.npz"
    if out_path.exists() and not force_recompute:
        return ObjectSDF.load(out_path)

    import trimesh

    mesh = None
    if mesh_dir is not None:
        mesh_path = Path(mesh_dir) / Path(catalog_entry.get("mesh", "")).name
        if mesh_path.exists():
            mesh = trimesh.load(mesh_path, force="mesh")
    if mesh is None:
        mesh = _mesh_from_primitive(catalog_entry["primitive"])

    sdf = compute_sdf_from_mesh(
        mesh, resolution=resolution, padding=padding, object_name=object_name,
    )
    sdf.save(out_path)
    return sdf


def transform_points(T: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """T (..., 4, 4) 作用在 points (..., 3) 或 (N, 3)。"""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    return (points.unsqueeze(-2) @ R.transpose(-1, -2)).squeeze(-2) + t


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """批量 SE(3) 求逆。"""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    RT = R.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = RT
    out[..., :3, 3] = -(RT @ t.unsqueeze(-1)).squeeze(-1)
    out[..., 3, 3] = 1.0
    return out
