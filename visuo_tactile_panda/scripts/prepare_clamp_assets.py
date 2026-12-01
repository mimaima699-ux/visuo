"""从吊弦装配 GLB 导出 Isaac/触觉用场景资产（线夹 = 抓取目标，其余零件 = 障碍物）。

GLB 为 Y 朝上；绕 X 轴 +90° 转成 Isaac 的 Z 朝上（右手系，不做镜像），
线夹圆环 / 导流环 / 吊弦朝上，接触线沿物体系 X 轴在下方。
物体系原点 = 主片+副片质心；线夹厚度（夹持方向）为物体系 Y。

用法::

    python -m scripts.prepare_clamp_assets
    python -m scripts.prepare_clamp_assets --glb "3D models/接触线线夹组合（1mm间隙）.glb"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

# GLB 几何名 → (英文键, 角色, 颜色)
PART_SPECS = {
    "主片": ("clamp_main", "target", [0.86, 0.56, 0.20]),
    "副片": ("clamp_aux", "target", [0.92, 0.66, 0.28]),
    "TB2809-2017 铜镁150接触线": ("contact_wire", "obstacle", [0.62, 0.40, 0.25]),
    "12B铜绞线.step": ("dropper_strand", "obstacle", [0.75, 0.48, 0.30]),
    "导流环 .step": ("flow_ring", "obstacle", [0.60, 0.62, 0.66]),
    "铜环线": ("copper_loop", "obstacle", [0.78, 0.50, 0.32]),
}
# 绞线 56 万面，碰撞/显示都用凸包（直径 5.2mm 的直圆柱）
HULL_PARTS = {"dropper_strand"}
MIN_BODY_FACES = 50


def _find_default_glb() -> Path:
    root = _PKG / "3D models"
    cands = sorted(root.rglob("*1mm*.glb")) or sorted(root.rglob("*.glb"))
    if not cands:
        raise FileNotFoundError(f"未找到 GLB：{root}")
    return cands[0]


def _clean_part(mesh, key: str):
    """焊接顶点 → 保留主要水密体 → 统一外法向。"""
    import trimesh

    mesh = mesh.copy()
    mesh.merge_vertices(digits_vertex=6)
    if key in HULL_PARTS:
        return mesh.convex_hull
    bodies = [b for b in mesh.split(only_watertight=False) if len(b.faces) >= MIN_BODY_FACES]
    for b in bodies:
        if b.is_watertight and b.volume < 0:
            b.invert()
    out = trimesh.util.concatenate(bodies)
    out.merge_vertices(digits_vertex=6)
    return out


def export_scene(glb: Path, out_dir: Path) -> dict:
    import trimesh

    scene = trimesh.load(str(glb), force="scene")
    R = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])

    raw = {}
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph.get(node)
        if gname not in PART_SPECS:
            print(f"  [跳过] 未登记零件: {gname}")
            continue
        g = scene.geometry[gname].copy()
        g.apply_transform(R @ T)
        raw[gname] = g

    targets = [raw[n] for n, s in PART_SPECS.items() if s[1] == "target" and n in raw]
    if len(targets) < 2:
        raise RuntimeError(f"GLB 中缺少主片/副片: {list(raw)}")
    center = trimesh.util.concatenate(targets).bounds.mean(axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for gname, (key, role, color) in PART_SPECS.items():
        if gname not in raw:
            continue
        m = _clean_part(raw[gname], key)
        m.apply_translation(-center)
        f = f"{key}.ply"
        m.export(str(out_dir / f))
        parts.append({"key": key, "name": gname, "role": role, "file": f, "color": color,
                      "collide": role == "obstacle"})
        print(f"  {key:15s} {role:8s} faces={len(m.faces):6d} watertight={m.is_watertight} "
              f"bounds={np.round(m.bounds, 4).tolist()}")

    T_obj_glb = np.eye(4)
    T_obj_glb[:3, :3] = R[:3, :3]
    T_obj_glb[:3, 3] = -center
    manifest = {
        "source": glb.name,
        "frame": "Z 朝上（GLB 绕 X +90°），原点=线夹质心，线夹厚度/夹持轴=Y，接触线沿 X",
        "T_obj_from_glb": T_obj_glb.tolist(),
        "grasp_axis": [0.0, 1.0, 0.0],
        "parts": parts,
        "sdf": {"target_pitch": 5e-4, "target_margin": 0.012,
                "obstacle_pitch": 2e-3, "obstacle_margin": 0.03,
                "obstacle_half_extent": [0.30, 0.15, 0.30]},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="准备吊弦线夹场景资产")
    parser.add_argument("--glb", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=_PKG / "assets" / "objects" / "dropper_1mm")
    parser.add_argument("--skip-sdf", action="store_true")
    args = parser.parse_args(argv)
    glb = args.glb or _find_default_glb()
    print(f"[资产] {glb}")
    export_scene(glb, args.out_dir)
    if not args.skip_sdf:
        import time

        from sensors.scene_sdf import _CACHE, load_scene_asset

        for f in ("target_sdf.npy", "obstacle_sdf.npy"):
            (args.out_dir / f).unlink(missing_ok=True)
        _CACHE.clear()
        t0 = time.time()
        asset = load_scene_asset(str(args.out_dir))
        print(f"[资产] SDF 网格完成 {time.time() - t0:.1f}s  target {asset.target_grid.data.shape} "
              f"obstacle {None if asset.obstacle_grid is None else asset.obstacle_grid.data.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
