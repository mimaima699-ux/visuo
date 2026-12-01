"""
多零件场景物体（线夹 + 障碍物）的几何与有符号距离场。

资产目录（assets/objects/<scene>/）由 scripts/prepare_clamp_assets.py 生成：
  manifest.json      零件列表（role = target | obstacle）
  <part>.ply         物体系（Z 朝上，原点 = 目标零件质心）下的水密网格
  target_sdf.npy     目标零件并集 SDF 网格（缺失时自动从 ply 重建）
  obstacle_sdf.npy   障碍物并集 SDF 网格

SDF 约定：外正内负，单位 m。网格由体素占据 + 欧氏距离变换得到；
目标零件在表面附近再用三角网格最近点做精确修正。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
_OBJECTS_DIR = _PKG_ROOT / "assets" / "objects"


@dataclass
class GridSDF:
    """规则网格 SDF；节点 i 位于 origin + i * pitch，三线性插值。"""

    data: np.ndarray
    origin: np.ndarray
    pitch: float

    def query(self, points: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.size == 0:
            return np.zeros(0, dtype=np.float64)
        idx = (p - self.origin) / self.pitch
        hi = np.asarray(self.data.shape, dtype=np.float64) - 1.0
        clamped = np.clip(idx, 0.0, hi)
        vals = map_coordinates(self.data, clamped.T, order=1, mode="nearest")
        outside = np.linalg.norm(idx - clamped, axis=1) * self.pitch
        return vals.astype(np.float64) + outside

    @property
    def upper(self) -> np.ndarray:
        return self.origin + (np.asarray(self.data.shape) - 1) * self.pitch


def compute_grid_sdf(meshes: Sequence, lo: np.ndarray, hi: np.ndarray, pitch: float) -> GridSDF:
    """体素占据（surface voxelize + fill）→ 内外 EDT → 有符号距离网格。"""
    from scipy.ndimage import distance_transform_edt

    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    axes = [lo[i] + np.arange(shape[i]) * pitch for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    occ = np.zeros(len(pts), dtype=bool)
    for m in meshes:
        vox = m.voxelized(pitch=pitch).fill()
        occ |= vox.is_filled(pts)
    occ = occ.reshape(tuple(shape))
    d_out = distance_transform_edt(~occ, sampling=pitch)
    d_in = distance_transform_edt(occ, sampling=pitch)
    sdf = np.where(occ, -(d_in - 0.5 * pitch), d_out - 0.5 * pitch)
    return GridSDF(data=sdf.astype(np.float32), origin=lo, pitch=float(pitch))


@dataclass
class ScenePart:
    key: str
    role: str
    mesh: object  # trimesh.Trimesh
    color: np.ndarray
    collide: bool = False
    _pseudo: Optional[tuple] = field(default=None, repr=False)
    _mm: Optional[object] = field(default=None, repr=False)

    def _pseudo_normals(self):
        """角度加权顶点法向 + 边法向（相邻面法向和），水密网格上最近点符号判定严格正确。"""
        if self._pseudo is None:
            m = self.mesh
            fn = np.asarray(m.face_normals, dtype=np.float64)
            faces = np.asarray(m.faces)
            vn = np.zeros((len(m.vertices), 3))
            ang = np.asarray(m.face_angles, dtype=np.float64)
            for k in range(3):
                np.add.at(vn, faces[:, k], fn * ang[:, k : k + 1])
            fe = np.asarray(m.faces_unique_edges)  # (F, 3)：边 k = (v_k, v_{k+1})
            en = np.zeros((len(m.edges_unique), 3))
            for k in range(3):
                np.add.at(en, fe[:, k], fn)
            self._pseudo = (vn, en, fe)
        return self._pseudo

    def _mesh_mm(self):
        if self._mm is None:
            m = self.mesh.copy()
            m.apply_scale(1000.0)
            self._mm = m
        return self._mm

    def exact_sdf(self, points: np.ndarray) -> np.ndarray:
        """到该零件表面的精确有符号距离（外正内负）。"""
        from trimesh.proximity import closest_point
        from trimesh.triangles import points_to_barycentric

        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.size == 0:
            return np.zeros(0)
        # trimesh 最近点内部容差是绝对量，毫米级三角形用米制会被错误吸附到边上，按毫米计算
        mm = self._mesh_mm()
        p = p * 1000.0
        c, d, tid = closest_point(mm, p)
        tid = np.asarray(tid, dtype=np.int64)
        vn, en, fe = self._pseudo_normals()
        faces = np.asarray(mm.faces)[tid]
        tri = np.asarray(mm.vertices)[faces]
        bary = points_to_barycentric(tri, c)
        n = np.asarray(self.mesh.face_normals, dtype=np.float64)[tid].copy()
        eps = 1e-6
        small = bary < eps
        n_small = small.sum(axis=1)
        # 落在顶点：bary 只有一个分量≈1
        vtx = n_small >= 2
        if np.any(vtx):
            k = np.argmax(bary[vtx], axis=1)
            n[vtx] = vn[faces[vtx, k]]
        # 落在边上：bary 第 k 个分量≈0 → 对边 (v_{k+1}, v_{k+2}) = 边号 (k+1)%3
        edge = n_small == 1
        if np.any(edge):
            k = np.argmax(small[edge], axis=1)
            n[edge] = en[fe[tid[edge], (k + 1) % 3]]
        s = np.sign(np.einsum("ij,ij->i", p - c, n))
        s[s == 0.0] = 1.0
        return s * np.asarray(d) * 1e-3


@dataclass
class SceneAsset:
    name: str
    root: Path
    parts: List[ScenePart]
    target_grid: GridSDF
    obstacle_grid: Optional[GridSDF]
    meta: Dict = field(default_factory=dict)
    # 体素化会把表面体素算作实心，网格 SDF 近表面有约 0.5 个体素的偏置，此带内必须精确计算
    refine_band: float = 1.5e-3

    @property
    def targets(self) -> List[ScenePart]:
        return [p for p in self.parts if p.role == "target"]

    @property
    def obstacles(self) -> List[ScenePart]:
        return [p for p in self.parts if p.role == "obstacle"]

    def target_sdf(self, points: np.ndarray, exact: bool = True) -> np.ndarray:
        """目标零件并集 SDF；|φ| < refine_band 的点用三角网格精确计算（并集取最小）。"""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        phi = self.target_grid.query(p)
        if not exact or p.size == 0:
            return phi
        near = np.abs(phi) < self.refine_band
        if not np.any(near):
            return phi
        q = p[near]
        out = phi.copy()
        out[near] = np.min([part.exact_sdf(q) for part in self.targets], axis=0)
        return out

    def obstacle_sdf(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.obstacle_grid is None:
            return np.full(len(p), np.inf)
        return self.obstacle_grid.query(p)


def scene_dir(scene: str) -> Path:
    path = Path(scene)
    return path if path.is_absolute() else _OBJECTS_DIR / path


def build_scene_sdfs(root: Path, manifest: Dict, parts: List[ScenePart]) -> None:
    """从零件网格重建 target / obstacle SDF 网格并写回 manifest。"""
    cfg = manifest.get("sdf", {})
    t_pitch = float(cfg.get("target_pitch", 5e-4))
    t_margin = float(cfg.get("target_margin", 0.012))
    o_pitch = float(cfg.get("obstacle_pitch", 2e-3))
    o_margin = float(cfg.get("obstacle_margin", 0.03))
    o_half = np.asarray(cfg.get("obstacle_half_extent", [0.30, 0.15, 0.30]), dtype=np.float64)

    targets = [p.mesh for p in parts if p.role == "target"]
    lo = np.min([m.bounds[0] for m in targets], axis=0) - t_margin
    hi = np.max([m.bounds[1] for m in targets], axis=0) + t_margin
    tg = compute_grid_sdf(targets, lo, hi, t_pitch)
    np.save(root / "target_sdf.npy", tg.data.astype(np.float16))
    manifest["target_sdf"] = {"file": "target_sdf.npy", "origin": tg.origin.tolist(), "pitch": tg.pitch}

    obstacles = [p.mesh for p in parts if p.role == "obstacle"]
    if obstacles:
        lo = np.min([m.bounds[0] for m in obstacles], axis=0) - o_margin
        hi = np.max([m.bounds[1] for m in obstacles], axis=0) + o_margin
        lo = np.maximum(lo, -o_half)
        hi = np.minimum(hi, o_half)
        og = compute_grid_sdf(obstacles, lo, hi, o_pitch)
        np.save(root / "obstacle_sdf.npy", og.data.astype(np.float16))
        manifest["obstacle_sdf"] = {"file": "obstacle_sdf.npy", "origin": og.origin.tolist(), "pitch": og.pitch}
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_grid(root: Path, entry: Optional[Dict]) -> Optional[GridSDF]:
    if not entry or not (root / entry["file"]).is_file():
        return None
    data = np.load(root / entry["file"]).astype(np.float32)
    return GridSDF(data=data, origin=np.asarray(entry["origin"], dtype=np.float64), pitch=float(entry["pitch"]))


_CACHE: Dict[str, SceneAsset] = {}


def load_scene_asset(scene: str) -> SceneAsset:
    """读取场景资产；SDF 网格缺失时从 ply 自动生成（约十几秒）。"""
    import trimesh

    root = scene_dir(scene)
    key = str(root.resolve())
    if key in _CACHE:
        return _CACHE[key]
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少场景资产 {manifest_path}，先运行: python -m scripts.prepare_clamp_assets")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    parts: List[ScenePart] = []
    for entry in manifest["parts"]:
        mesh = trimesh.load(str(root / entry["file"]), force="mesh", process=False)
        parts.append(
            ScenePart(
                key=entry["key"],
                role=entry["role"],
                mesh=mesh,
                color=np.asarray(entry.get("color", [0.7, 0.7, 0.7]), dtype=np.float64),
                collide=bool(entry.get("collide", entry["role"] == "obstacle")),
            )
        )

    tg = _load_grid(root, manifest.get("target_sdf"))
    og = _load_grid(root, manifest.get("obstacle_sdf"))
    has_obstacles = any(p.role == "obstacle" for p in parts)
    if tg is None or (has_obstacles and og is None):
        print(f"[场景] 生成 SDF 网格: {root}")
        build_scene_sdfs(root, manifest, parts)
        tg = _load_grid(root, manifest.get("target_sdf"))
        og = _load_grid(root, manifest.get("obstacle_sdf"))

    asset = SceneAsset(name=root.name, root=root, parts=parts, target_grid=tg, obstacle_grid=og, meta=manifest)
    _CACHE[key] = asset
    return asset
