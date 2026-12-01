import numpy as np
import trimesh

from visuo.geometry import SDFGrid, sample_pad_surface, transform_points


def test_pad_grid_excludes_rounded_corners():
    points = sample_pad_surface(.02, .02, spacing=.001, corner_radius=.002)
    assert len(points) > 0
    assert not np.any(np.all(np.isclose(points[:, :2], [.01, .01]), axis=1))
    assert np.any(np.all(np.isclose(points[:, :2], [0, 0]), axis=1))


def test_transform_points():
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    np.testing.assert_allclose(transform_points(transform, [[0, 0, 0]]), [[1, 2, 3]])


def test_sdf_sign_interpolation_and_cache(tmp_path):
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=[.08, .06, .05]).export(path)
    sdf = SDFGrid.from_mesh(path, resolution=24, batch_size=2048)
    values = sdf.query(np.array([[0, 0, 0], [.08, 0, 0], [.04, 0, 0]]))
    assert values[0] < 0
    assert values[1] > 0
    assert abs(values[2]) < .004
    cache = tmp_path / "box.npz"
    sdf.save_npz(cache)
    loaded = SDFGrid.load_npz(cache)
    np.testing.assert_allclose(loaded.query([[0, 0, 0]]), sdf.query([[0, 0, 0]]))


def test_sdf_outside_extension():
    sdf = SDFGrid(np.ones((2, 2, 2)), np.zeros(3), 1.0)
    np.testing.assert_allclose(sdf.query([[2, 0, 0]]), [2.0])
