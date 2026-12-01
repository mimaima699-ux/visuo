"""触觉传感器离散化单元测试。"""

from __future__ import annotations

import numpy as np

from env.tactile_sensor import PadGeometry, PaxiniPX6AXSensor, build_dual_paxini_sensors


def test_taxel_grid_shape():
    sensor = PaxiniPX6AXSensor(
        pad_name="left",
        geometry=PadGeometry(width=0.022, height=0.036, taxel_spacing=0.002),
    )
    # 约 11 x 18
    assert sensor.num_taxels > 50
    assert sensor.taxel_points_local.shape == (sensor.num_taxels, 3)


def test_world_transform():
    sensor = PaxiniPX6AXSensor(pad_name="left")
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.2, 0.3]
    pts = sensor.taxel_points_world(T)
    assert np.allclose(pts.mean(axis=0)[:1], sensor.taxel_points_local.mean(axis=0)[:1] + 0.1, atol=1e-6)
    assert np.allclose(pts[:, 0], sensor.taxel_points_local[:, 0] + 0.1)


def test_contact_mapping():
    sensor = PaxiniPX6AXSensor(pad_name="left", force_threshold=0.05, binary=True)
    T = np.eye(4)
    taxels = sensor.taxel_points_world(T)
    # 在第一个触元附近放一个接触
    reading = sensor.map_contacts_to_taxels(
        T, contact_positions_world=[taxels[0]], contact_forces=[0.2],
    )
    assert reading.activations[0] == 1.0
    assert reading.activations.sum() >= 1.0


def test_dual_sensors():
    sensors = build_dual_paxini_sensors()
    assert set(sensors.keys()) == {"left", "right"}
    assert sensors["left"].geometry.inward_normal_sign == -1.0
    assert sensors["right"].geometry.inward_normal_sign == +1.0
