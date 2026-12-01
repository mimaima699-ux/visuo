"""因子残差与 SE(3) 工具测试。"""

from __future__ import annotations

import numpy as np
import torch

from estimator.factors import (
    WelschLoss,
    se3_exp,
    se3_log,
    visual_residual,
)
from estimator.sdf_utils import DifferentiableSDF, ObjectSDF, invert_se3
from estimator.factors import penetration_residual, tactile_pull_residual


def test_se3_log_exp_roundtrip():
    twist = torch.tensor([[0.01, -0.02, 0.03, 0.1, -0.05, 0.02]], dtype=torch.float32)
    T = se3_exp(twist)
    twist2 = se3_log(T)
    assert torch.allclose(twist, twist2, atol=1e-4)


def test_visual_residual_identity():
    T = torch.eye(4).unsqueeze(0)
    r = visual_residual(T, T)
    assert torch.allclose(r, torch.zeros_like(r), atol=1e-6)


def test_visual_residual_translation():
    xi = torch.eye(4).unsqueeze(0)
    zeta = torch.eye(4).unsqueeze(0)
    zeta[0, :3, 3] = torch.tensor([0.05, 0.0, 0.0])
    r = visual_residual(xi, zeta)
    assert abs(r[0, 0].item() - 0.05) < 1e-4


def test_welsch_loss():
    loss = WelschLoss(c=1.0)
    e = torch.tensor([0.0, 1.0, 10.0])
    rho = loss(e)
    assert rho[0].item() == 0.0
    assert rho[1] < rho[2] < 1.0


def _toy_sdf(res: int = 32) -> ObjectSDF:
    """中心球体 SDF（半径 0.05）。"""
    origin = np.array([-0.1, -0.1, -0.1], dtype=np.float32)
    voxel = 0.2 / (res - 1)
    zz, yy, xx = np.meshgrid(
        *[origin[i] + np.arange(res) * voxel for i in range(3)][::-1],
        indexing="ij",
    )
    # grid 索引 (z,y,x)
    coords = np.stack([xx, yy, zz], axis=-1)
    dist = np.linalg.norm(coords, axis=-1) - 0.05
    return ObjectSDF(grid=dist.astype(np.float32), origin=origin, voxel_size=voxel, resolution=res)


def test_tactile_and_pen_residuals():
    sdf = DifferentiableSDF(_toy_sdf())
    xi = torch.eye(4).unsqueeze(0)
    # 球外一点（应有正 SDF → 触觉拉近残差 > 0）
    pts = torch.tensor([[[0.08, 0.0, 0.0]]], dtype=torch.float32)
    act = torch.tensor([[1.0]], dtype=torch.float32)
    r_tac = tactile_pull_residual(xi, pts, act, sdf)
    assert r_tac.item() > 0

    # 球内一点（负 SDF → 穿透残差 < 0）
    pts_in = torch.tensor([[[0.01, 0.0, 0.0]]], dtype=torch.float32)
    r_pen = penetration_residual(xi, pts_in, sdf)
    assert r_pen.item() < 0


def test_invert_se3():
    T = se3_exp(torch.tensor([[0.1, 0.2, -0.1, 0.3, 0.0, -0.2]]))
    I = invert_se3(T) @ T
    assert torch.allclose(I, torch.eye(4), atol=1e-5)
