"""
预计算 YCB 物体 SDF 网格。

用法:
  python -m scripts.generate_sdfs
  python -m scripts.generate_sdfs --resolution 128 --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证包根在 path 中
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from benchmarks.runner import _load_catalog
from estimator.sdf_utils import load_or_create_sdf


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="预计算物体 SDF")
    parser.add_argument("--resolution", type=int, default=128, help="SDF 网格分辨率")
    parser.add_argument("--padding", type=float, default=0.05, help="包围盒外扩 (m)")
    parser.add_argument("--force", action="store_true", help="强制重新计算")
    parser.add_argument(
        "--objects", nargs="*", default=None,
        help="指定物体名；默认全部 catalog",
    )
    args = parser.parse_args(argv)

    catalog = _load_catalog()

    names = args.objects or list(catalog.keys())
    sdf_dir = _PKG_ROOT / "assets" / "objects" / "sdf"
    mesh_dir = _PKG_ROOT / "assets" / "objects" / "ycb" / "meshes"

    for name in names:
        if name not in catalog:
            print(f"[跳过] 未知物体: {name}")
            continue
        if catalog[name]["primitive"]["type"] == "scene":
            print(f"[跳过] {name} 为场景资产，用 python -m scripts.prepare_clamp_assets 生成")
            continue
        print(f"[SDF] 计算 {name} @ {args.resolution}^3 ...")
        sdf = load_or_create_sdf(
            object_name=name,
            catalog_entry=catalog[name],
            sdf_dir=sdf_dir,
            mesh_dir=mesh_dir,
            resolution=args.resolution,
            padding=args.padding,
            force_recompute=args.force,
        )
        print(
            f"  → 已保存 {sdf_dir / (name + '.npz')} "
            f"(voxel={sdf.voxel_size:.5f} m, origin={sdf.origin})"
        )


if __name__ == "__main__":
    main()
