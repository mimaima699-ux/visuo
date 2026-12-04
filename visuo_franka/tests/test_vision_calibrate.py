import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vision_calibrate import handeye, make_transform, object_grid, pixel_residuals, refine


def test_eye_to_hand_direction_with_known_metric_transforms():
    rng = np.random.default_rng(16)
    x = make_transform([0.3, -0.2, 0.1], [0.8, 0.2, 0.4])
    y = make_transform([-0.1, 0.15, 0.3], [0.01, -0.02, 0.12])
    g = np.array([make_transform(rng.normal(size=3)*0.3, rng.normal(size=3)*0.2) for _ in range(20)])
    c = np.linalg.inv(x) @ g @ y
    estimated_x, estimated_y = handeye(g, c)
    np.testing.assert_allclose(estimated_x, x, atol=1e-10)
    np.testing.assert_allclose(estimated_y, y, atol=1e-10)


def test_joint_pixel_refinement_recovers_known_camera_and_mount():
    rng = np.random.default_rng(42)
    x = make_transform([0.2, -0.1, 0.3], [0.6, 0.1, 0.3])
    y = make_transform([-0.1, 0.2, -0.1], [0.01, 0.02, 0.1])
    c = np.array([make_transform(rng.normal(size=3)*0.2,
                  np.r_[rng.uniform(-0.2, 0.1, 2), rng.uniform(0.7, 1.1)]) for _ in range(16)])
    g = x @ c @ np.linalg.inv(y)
    obj = object_grid(11, 8, 0.015).astype(np.float64)
    k = np.array([[650., 0, 640], [0, 650, 360], [0, 0, 1]])
    dist = np.zeros(5)
    corners = np.array([cv2.projectPoints(obj, Rotation.from_matrix(t[:3, :3]).as_rotvec(),
                                        t[:3, 3], k, dist)[0] for t in c])
    initial_x = x @ make_transform([0.005, -0.006, 0.003], [0.002, -0.003, 0.004])
    initial_y = y @ make_transform([-0.004, 0.003, 0.005], [-0.003, 0.002, -0.002])
    xx, yy, info = refine(initial_x, initial_y, g, obj, corners, k, dist)
    assert info['success']
    np.testing.assert_allclose(xx, x, atol=1e-7)
    np.testing.assert_allclose(yy, y, atol=1e-7)
