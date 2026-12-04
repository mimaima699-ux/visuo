from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import time


@dataclass
class PoseEstimate:
    transform: np.ndarray
    fitness: float
    rmse: float


class Open3DPoseEstimator:
    def __init__(self, cad_path: Path) -> None:
        mesh = o3d.io.read_triangle_mesh(str(cad_path))
        if mesh.is_empty():
            raise ValueError(f"无法读取 CAD 网格：{cad_path}")
        mesh.scale(0.001, center=(0.0, 0.0, 0.0))
        mesh.compute_vertex_normals()
        extent = mesh.get_axis_aligned_bounding_box().get_extent()
        self.voxel = float(np.clip(np.min(extent) / 10.0, 0.0012, 0.0030))
        self.threshold = self.voxel * 3.0
        self.min_depth_pixels = 50
        self.min_cloud_points = 30
        self.min_fitness = 0.08
        self.max_rmse = self.threshold
        source = mesh.sample_points_uniformly(number_of_points=50000)
        self.source = source.voxel_down_sample(self.voxel)
        self.source.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel * 4, max_nn=50)
        )
        self.source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            self.source,
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel * 7, max_nn=150),
        )
        self.last_global_registration = 0.0

    def point_cloud(
        self,
        depth: np.ndarray,
        mask: np.ndarray,
        intrinsics,
        depth_scale: float,
    ) -> o3d.geometry.PointCloud:
        mask = (mask > 0).astype(np.uint8)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
        z = depth.astype(np.float32) * depth_scale
        valid = (mask > 0) & np.isfinite(z) & (z > 0.1) & (z < 3.0)
        v, u = np.nonzero(valid)
        z = z[v, u]
        if z.size < self.min_depth_pixels:
            return o3d.geometry.PointCloud()
        points = np.column_stack(
            (
                (u - intrinsics.ppx) * z / intrinsics.fx,
                (v - intrinsics.ppy) * z / intrinsics.fy,
                z,
            )
        )
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud = cloud.voxel_down_sample(self.voxel)
        if len(cloud.points) > 30:
            cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if len(cloud.points) >= 30:
            cloud.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel * 4, max_nn=50)
            )
        return cloud

    def estimate(
        self,
        target: o3d.geometry.PointCloud,
        previous: np.ndarray | None = None,
    ) -> PoseEstimate | None:
        if len(target.points) < self.min_cloud_points:
            return None
        reg = o3d.pipelines.registration
        threshold = self.threshold
        if previous is not None:
            tracked = reg.registration_icp(
                self.source,
                target,
                threshold,
                previous,
                reg.TransformationEstimationPointToPoint(),
                reg.ICPConvergenceCriteria(max_iteration=40),
            )
            if tracked.fitness >= self.min_fitness and tracked.inlier_rmse <= self.max_rmse:
                return PoseEstimate(tracked.transformation, tracked.fitness, tracked.inlier_rmse)
            if time.monotonic() - self.last_global_registration < 0.5:
                return None

        self.last_global_registration = time.monotonic()
        target_fpfh = reg.compute_fpfh_feature(
            target,
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel * 7, max_nn=150),
        )
        initial = reg.registration_ransac_based_on_feature_matching(
            self.source,
            target,
            self.source_fpfh,
            target_fpfh,
            False,
            threshold,
            reg.TransformationEstimationPointToPoint(False),
            3,
            [
                reg.CorrespondenceCheckerBasedOnEdgeLength(0.8),
                reg.CorrespondenceCheckerBasedOnDistance(threshold),
            ],
            reg.RANSACConvergenceCriteria(100000, 0.999),
        )
        refined = reg.registration_icp(
            self.source,
            target,
            threshold,
            initial.transformation,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=80),
        )
        if refined.fitness < self.min_fitness or refined.inlier_rmse > self.max_rmse:
            return None
        return PoseEstimate(refined.transformation, refined.fitness, refined.inlier_rmse)


def euler_xyz_degrees(rotation: np.ndarray) -> tuple[float, float, float]:
    sy = float(np.hypot(rotation[0, 0], rotation[1, 0]))
    singular = sy < 1e-8
    if not singular:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arctan2(-rotation[2, 0], sy)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        pitch = np.arctan2(-rotation[2, 0], sy)
        yaw = 0.0
    return tuple(float(value) for value in np.degrees((roll, pitch, yaw)))
