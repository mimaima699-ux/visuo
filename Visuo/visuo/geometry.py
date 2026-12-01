"""Metric SDF grid and tactile-pad surface sampling.

Coordinates are in meters. SDF values are positive outside a closed object.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
import trimesh


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 frame transform to an N x 3 point array."""
    transform = np.asarray(transform, dtype=float)
    points = np.asarray(points, dtype=float)
    if transform.shape != (4, 4) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected a 4x4 transform and an (N,3) point array")
    return points @ transform[:3, :3].T + transform[:3, 3]


def sample_pad_surface(
    width: float,
    length: float,
    spacing: float = 0.001,
    corner_radius: float = 0.002,
) -> np.ndarray:
    """Sample the rounded rectangle's planar XY contact surface at Z=0."""
    width, length, spacing, corner_radius = map(float, (width, length, spacing, corner_radius))
    if width <= 0 or length <= 0 or spacing <= 0:
        raise ValueError("Pad dimensions and spacing must be positive")
    if not 0 <= corner_radius <= min(width, length) / 2:
        raise ValueError("corner_radius exceeds half the shortest pad side")
    x = np.arange(-width / 2, width / 2 + spacing * 0.5, spacing)
    y = np.arange(-length / 2, length / 2 + spacing * 0.5, spacing)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dx = np.maximum(np.abs(xx) - (width / 2 - corner_radius), 0.0)
    dy = np.maximum(np.abs(yy) - (length / 2 - corner_radius), 0.0)
    mask = dx * dx + dy * dy <= corner_radius * corner_radius + 1e-15
    points = np.column_stack((xx[mask], yy[mask], np.zeros(np.count_nonzero(mask))))
    if not len(points):
        raise ValueError("Pad grid has no points; reduce spacing")
    return points


@dataclass(frozen=True)
class SDFGrid:
    """Uniform cubic grid indexed as values[x, y, z]."""

    values: np.ndarray
    origin: np.ndarray
    voxel_size: float

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        origin = np.asarray(self.origin, dtype=float)
        if values.ndim != 3 or min(values.shape) < 2 or origin.shape != (3,):
            raise ValueError("SDF needs a 3D grid and a three-dimensional origin")
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(origin)) or self.voxel_size <= 0:
            raise ValueError("SDF grid must contain finite values and have positive spacing")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "origin", origin)

    @classmethod
    def from_mesh(
        cls, mesh_path: str | Path, resolution: int = 128, padding: float = 0.1,
        batch_size: int = 8192,
    ) -> "SDFGrid":
        """Build from a watertight triangle mesh; expensive at 128 cubed."""
        if resolution < 4 or padding <= 0 or batch_size < 1:
            raise ValueError("resolution >= 4, padding > 0 and batch_size >= 1 are required")
        mesh = trimesh.load_mesh(str(mesh_path), process=True)
        if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight:
            raise ValueError("Object mesh must be one watertight triangle mesh")
        if not np.isfinite(mesh.vertices).all():
            raise ValueError("Mesh vertices must be finite")
        bounds = np.asarray(mesh.bounds, dtype=float)
        center = bounds.mean(axis=0)
        side = float(np.max(bounds[1] - bounds[0]) * (1 + 2 * padding))
        if side <= 0:
            raise ValueError("Mesh has zero extent")
        origin = center - side / 2
        voxel_size = side / (resolution - 1)
        values = np.empty((resolution, resolution, resolution), dtype=np.float32)
        flat = values.reshape(-1)
        for start in range(0, flat.size, batch_size):
            stop = min(start + batch_size, flat.size)
            indices = np.column_stack(np.unravel_index(np.arange(start, stop), values.shape))
            points = origin + indices * voxel_size
            # Trimesh uses the opposite sign: positive inside, negative outside.
            flat[start:stop] = -trimesh.proximity.signed_distance(mesh, points)
        return cls(values, origin, voxel_size)

    def query(self, points_object: np.ndarray) -> np.ndarray:
        """Trilinear SDF query; extend outside grid by distance to its bounds."""
        points = np.asarray(points_object, dtype=float)
        if points.ndim == 1 and points.shape == (3,):
            points = points[None, :]
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points_object must have shape (N,3) with finite entries")
        coordinate = (points - self.origin) / self.voxel_size
        bound = np.asarray(self.values.shape, dtype=float) - 1
        clipped = np.clip(coordinate, 0, bound)
        value = map_coordinates(self.values, clipped.T, order=1, mode="nearest", prefilter=False)
        outside_distance = np.linalg.norm((coordinate - clipped) * self.voxel_size, axis=1)
        return np.asarray(value, dtype=float) + outside_distance

    def save_npz(self, path: str | Path) -> None:
        np.savez_compressed(path, values=self.values, origin=self.origin, voxel_size=self.voxel_size)

    @classmethod
    def load_npz(cls, path: str | Path) -> "SDFGrid":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["values"], data["origin"], float(data["voxel_size"]))
