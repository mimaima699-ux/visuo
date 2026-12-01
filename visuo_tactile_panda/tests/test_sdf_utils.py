"""SDF 生成与查询测试。"""

from __future__ import annotations

import numpy as np
import torch

from estimator.sdf_utils import DifferentiableSDF, compute_sdf_from_mesh, _mesh_from_primitive


def test_compute_sdf_box():
    mesh = _mesh_from_primitive({"type": "box", "size": [0.06, 0.06, 0.06]})
    sdf = compute_sdf_from_mesh(mesh, resolution=32, padding=0.03, object_name="box")
    assert sdf.grid.shape == (32, 32, 32)
    # 原点附近（盒子中心）应为内部负值
    center = np.zeros(3)
    phi_c = sdf.query_numpy(center)
    assert phi_c < 0
    # 远处为正
    far = np.array([0.2, 0.0, 0.0])
    assert sdf.query_numpy(far) > 0


def test_diff_sdf_matches_numpy():
    mesh = _mesh_from_primitive({"type": "sphere", "radius": 0.04})
    sdf = compute_sdf_from_mesh(mesh, resolution=24, padding=0.04)
    diff = DifferentiableSDF(sdf)
    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.03, 0.02, -0.01]], dtype=np.float32)
    np_vals = sdf.query_numpy(pts)
    torch_vals = diff(torch.from_numpy(pts)).detach().numpy()
    assert np.allclose(np_vals, torch_vals, atol=5e-3)
