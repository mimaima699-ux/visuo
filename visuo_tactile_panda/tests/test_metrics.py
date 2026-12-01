"""ADD / ADD-S 指标测试。"""

from __future__ import annotations

import numpy as np

from benchmarks.metrics import add, add_s, sample_model_points


def test_add_identity():
    pts = sample_model_points({"type": "box", "size": [0.1, 0.1, 0.1]}, n=100)
    T = np.eye(4)
    assert add(T, T, pts) < 1e-9


def test_add_translation():
    pts = sample_model_points({"type": "box", "size": [0.1, 0.1, 0.1]}, n=100)
    T_gt = np.eye(4)
    T_est = np.eye(4)
    T_est[:3, 3] = [0.01, 0, 0]
    err = add(T_gt, T_est, pts)
    assert abs(err - 0.01) < 1e-6


def test_add_s_symmetric_cylinder():
    pts = sample_model_points({"type": "cylinder", "radius": 0.03, "height": 0.1}, n=200)
    T_gt = np.eye(4)
    # 绕 z 轴旋转 90° —— 圆柱对称，ADD-S 应接近 0
    T_est = np.eye(4)
    T_est[:3, :3] = np.array([
        [0, -1, 0],
        [1, 0, 0],
        [0, 0, 1],
    ], dtype=np.float64)
    err_s = add_s(T_gt, T_est, pts)
    err = add(T_gt, T_est, pts)
    assert err_s < err
    # 体积采样非完美表面对称，阈值略放宽
    assert err_s < 0.01
