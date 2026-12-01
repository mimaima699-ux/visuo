"""吊弦线夹场景资产、精确 SDF 与抓取规划冒烟测试（不启 Isaac）。"""

from pathlib import Path

import numpy as np
import pytest

_PKG = Path(__file__).resolve().parents[1]
_SCENE = _PKG / "assets" / "objects" / "dropper_1mm"

pytestmark = pytest.mark.skipif(not (_SCENE / "manifest.json").is_file(),
                                reason="先运行 python -m scripts.prepare_clamp_assets")


def _asset():
    from sensors.scene_sdf import load_scene_asset

    return load_scene_asset("dropper_1mm")


def test_catalog_entry_is_scene():
    from benchmarks.runner import _load_catalog

    prim = _load_catalog()["wire_clamp_1mm"]["primitive"]
    assert prim["type"] == "scene" and prim["scene"] == "dropper_1mm"


def test_parts_and_orientation():
    a = _asset()
    keys = {p.key: p for p in a.parts}
    assert {p.key for p in a.targets} == {"clamp_main", "clamp_aux"}
    assert {"contact_wire", "dropper_strand", "flow_ring", "copper_loop"} <= set(keys)
    # 圆环/绞线朝上，接触线在线夹下方
    assert keys["dropper_strand"].mesh.bounds[0][2] > 0.03
    assert keys["flow_ring"].mesh.bounds[1][2] > 0.05
    assert keys["contact_wire"].mesh.bounds[1][2] < 0.0
    assert all(p.mesh.is_watertight for p in a.parts)


def test_exact_sdf_sign_near_face():
    a = _asset()
    # (x,z)=(-13.49,-9.68)mm 处线夹侧面在 y=+9.75mm；面外 0.07mm、面内 0.25mm
    pts = np.array([[-0.01349, 0.00982, -0.00968], [-0.01349, 0.0095, -0.00968], [0.0, 0.05, 0.0]])
    phi = a.target_sdf(pts)
    assert 0.0 < phi[0] < 2e-4
    assert phi[1] < 0.0
    assert phi[2] > 0.03


def test_planner_contact_both_pads():
    from env.grasp_planner import SceneGraspPlanner

    a = _asset()
    planner = SceneGraspPlanner(a, verbose=False)
    cands = planner.candidates_for_theta(np.radians(120.0))
    assert cands
    best = max(cands, key=lambda c: c.score)
    ref = planner.refine(best)
    assert ref is not None and min(ref.n_pos, ref.n_neg) >= planner.min_taxels
    assert 0.009 < ref.q_close < 0.02
