"""离线检查场景抓取规划：不启 Isaac，按 Isaac 中的闭合逻辑模拟每个抓取的触元激活。

用法::

    python -m scripts.check_scene_grasps --pos 0.45 0 0.40 --n 8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from env.franka_kin import fk_tcp
from env.grasp_planner import SceneGraspPlanner
from sensors.rigid_contact import rigid_contact_activation
from sensors.scene_sdf import load_scene_asset


def simulate_squeeze(asset, T_obj_tcp, touch_tol=2e-4, band=1e-4, step=4e-4, inset=0.004):
    """与 IsaacPandaEnv.squeeze_to_contact 相同的停止条件；返回 (单指开口, 各侧激活数, 各侧 min φ)。"""
    g = np.linspace(-0.0095, 0.0095, 20)
    xx, zz = np.meshgrid(g, g)
    tax = np.c_[xx.ravel(), np.zeros(xx.size), zz.ravel()]
    w = 0.08
    d = {}
    while w > 0:
        w = max(w - step, 0.0)
        q = 0.5 * w
        d = {}
        for s, name in ((1, "left"), (-1, "right")):
            pts = tax.copy()
            pts[:, 1] = s * (q - inset)
            d[name] = asset.target_sdf(pts @ T_obj_tcp[:3, :3].T + T_obj_tcp[:3, 3])
        mins = {k: float(v.min()) for k, v in d.items()}
        if max(mins.values()) <= touch_tol or min(mins.values()) < -0.0015:
            break
    n = {k: int(rigid_contact_activation(v, touch_tol, band)[0].sum()) for k, v in d.items()}
    return 0.5 * w, n, mins


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="dropper_1mm")
    ap.add_argument("--pos", type=float, nargs=3, default=[0.45, 0.0, 0.40])
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args(argv)

    home = np.array([0.0, -0.55, 0.0, -2.1, 0.0, 1.55, 0.785])
    asset = load_scene_asset(args.scene)
    t0 = time.time()
    planner = SceneGraspPlanner(asset)
    T = np.eye(4)
    c, s = np.cos(np.radians(args.yaw_deg)), np.sin(np.radians(args.yaw_deg))
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = args.pos
    plans = planner.plan(args.n, T, home)
    print(f"规划 {len(plans)} 个，用时 {time.time() - t0:.1f}s")
    Tinv = np.linalg.inv(T)
    bad = 0
    for k, p in enumerate(plans):
        T_ot = Tinv @ fk_tcp(p.q_grasp)
        q, n, mins = simulate_squeeze(asset, T_ot)
        ok = min(n.values()) >= 3
        bad += not ok
        print(f"  #{k + 1} θ={np.degrees(p.cand.theta):4.0f}° 闭合 q={q * 1e3:.1f}mm  "
              f"激活 L={n['left']:3d} R={n['right']:3d}  min φ L={mins['left'] * 1e3:+.2f} R={mins['right'] * 1e3:+.2f}mm"
              + ("" if ok else "  <-- 单侧接触不足"))
    print(f"双侧接触成功 {len(plans) - bad}/{len(plans)}")
    prev = home
    for k, p in enumerate(plans):
        t0 = time.time()
        path = planner.plan_transit(prev, p.q_far, Tinv)
        print(f"  转移 → #{k + 1}: " + ("无解" if path is None else f"{len(path)} 个路点") + f" ({time.time() - t0:.1f}s)")
        prev = p.q_far
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
