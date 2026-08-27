"""Open3D helpers for live, bounded multi-frame point-cloud fusion."""

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class RegistrationResult:
    transformation: np.ndarray
    fitness: float
    inlier_rmse: float
    translation_m: float
    rotation_deg: float
    accepted: bool


def numpy_to_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape Nx3")
    if colors.shape != points.shape:
        raise ValueError("colors must have shape Nx3 and match points")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64, copy=False))
    cloud.colors = o3d.utility.Vector3dVector(
        colors.astype(np.float64, copy=False) / 255.0
    )
    return cloud


def rotation_angle_deg(transformation: np.ndarray) -> float:
    cosine = np.clip((np.trace(transformation[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def register_current_to_previous(
    current: o3d.geometry.PointCloud,
    previous: o3d.geometry.PointCloud,
    initial: np.ndarray | None = None,
    registration_voxel_m: float = 0.025,
    max_correspondence_m: float = 0.08,
    min_fitness: float = 0.25,
    max_translation_m: float = 0.20,
    max_rotation_deg: float = 20.0,
) -> RegistrationResult:
    """Estimate the transform from the current camera frame to the previous one."""
    if registration_voxel_m <= 0.0 or max_correspondence_m <= 0.0:
        raise ValueError("registration distances must be positive")
    source = current.voxel_down_sample(registration_voxel_m)
    target = previous.voxel_down_sample(registration_voxel_m)
    if len(source.points) < 100 or len(target.points) < 100:
        return RegistrationResult(
            np.eye(4), 0.0, float("inf"), 0.0, 0.0, False
        )

    normal_radius = 3.0 * registration_voxel_m
    normal_search = o3d.geometry.KDTreeSearchParamHybrid(
        radius=normal_radius, max_nn=30
    )
    target.estimate_normals(normal_search)
    source.estimate_normals(normal_search)
    initial = np.eye(4) if initial is None else np.asarray(initial, dtype=np.float64)

    coarse = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_m,
        initial,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
    )
    fine_distance = max(1.5 * registration_voxel_m, max_correspondence_m / 2.0)
    fine = o3d.pipelines.registration.registration_icp(
        source,
        target,
        fine_distance,
        coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
    )
    transformation = np.asarray(fine.transformation)
    translation = float(np.linalg.norm(transformation[:3, 3]))
    rotation = rotation_angle_deg(transformation)
    accepted = (
        np.isfinite(transformation).all()
        and fine.fitness >= min_fitness
        and translation <= max_translation_m
        and rotation <= max_rotation_deg
    )
    return RegistrationResult(
        transformation=transformation,
        fitness=float(fine.fitness),
        inlier_rmse=float(fine.inlier_rmse),
        translation_m=translation,
        rotation_deg=rotation,
        accepted=accepted,
    )


def integrate_cloud(
    fused: o3d.geometry.PointCloud,
    current: o3d.geometry.PointCloud,
    camera_to_world: np.ndarray,
    map_voxel_m: float,
    max_map_points: int,
) -> o3d.geometry.PointCloud:
    """Transform a frame into world coordinates and merge it into a bounded map."""
    if map_voxel_m <= 0.0 or max_map_points <= 0:
        raise ValueError("map voxel and point limit must be positive")
    world_current = o3d.geometry.PointCloud(current)
    world_current.transform(camera_to_world)
    fused += world_current
    fused = fused.voxel_down_sample(map_voxel_m)
    if len(fused.points) > max_map_points:
        fused = fused.random_down_sample(max_map_points / len(fused.points))
    return fused
