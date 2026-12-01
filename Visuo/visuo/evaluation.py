"""ADD-S evaluation used by the paper when ground-truth poses are available."""

from __future__ import annotations

import numpy as np
import trimesh

from .geometry import transform_points


def add_s(mesh: trimesh.Trimesh, estimated_pose: np.ndarray, true_pose: np.ndarray) -> float:
    """Mean estimated-vertex to ground-truth mesh-surface distance, in meters."""
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("mesh must be a nonempty Trimesh with faces")
    estimated_vertices = transform_points(np.asarray(estimated_pose, dtype=float), mesh.vertices)
    truth_mesh = mesh.copy()
    truth_mesh.apply_transform(np.asarray(true_pose, dtype=float))
    _, distances, _ = trimesh.proximity.closest_point(truth_mesh, estimated_vertices)
    return float(np.mean(distances))
