import numpy as np
import trimesh

from visuo.evaluation import add_s


def test_add_s_identical_pose_is_zero():
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    np.testing.assert_allclose(add_s(mesh, np.eye(4), np.eye(4)), 0, atol=1e-12)


def test_add_s_translation():
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    moved = np.eye(4)
    moved[2, 3] = 0.2
    np.testing.assert_allclose(add_s(mesh, moved, np.eye(4)), 0.15)


def test_add_s_matches_surface_not_only_vertices():
    mesh = trimesh.creation.box(extents=[1, 1, 1])
    moved = np.eye(4)
    moved[0, 3] = .2
    assert add_s(mesh, moved, np.eye(4)) < .2
