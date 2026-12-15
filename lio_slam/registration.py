"""LIO-only ICP registration copied from LocBench V2 and its loop verifier."""
from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .geometry import transform


@dataclass
class Registration:
    transform: np.ndarray
    fitness: float
    rmse: float
    accepted: bool


def cloud(points, voxel=0.3, normals=False):
    """Create an Open3D cloud and optionally downsample and estimate normals."""
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points)))
    if voxel:
        result = result.voxel_down_sample(voxel)
    if normals:
        result.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=25))
    return result


def loop_icp(source, target, initial, iterations=30):
    """Original LocBench V1 geometric loop verification backend."""
    src, dst = cloud(source, 0), cloud(target, 0, True)
    objective = o3d.pipelines.registration.TransformationEstimationPointToPlane(
        o3d.pipelines.registration.HuberLoss(0.3))
    result = o3d.pipelines.registration.registration_icp(
        src, dst, 1.5, initial, objective,
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iterations))
    ok = result.fitness >= 0.25 and result.inlier_rmse < 0.8 and np.isfinite(result.transformation).all()
    return Registration(result.transformation, result.fitness, result.inlier_rmse, ok)


class LocalMapICP:
    """LocBench V2 two-stage point-to-plane registration against a cached map."""

    def __init__(self, points, correspondence_m=(1.2, 0.5), huber_m=0.15):
        self.tree = cKDTree(points)
        self.target = cloud(points, 0)
        self.correspondence_m = correspondence_m
        self.huber_m = huber_m
        self.target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.2, max_nn=30))

    def align(self, source, initial):
        """Align a source scan using coarse-to-fine point-to-plane ICP."""
        estimate = initial.copy()
        src = cloud(source, 0)
        objective = o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.HuberLoss(self.huber_m))
        for distance in self.correspondence_m:
            result = o3d.pipelines.registration.registration_icp(
                src, self.target, distance, estimate, objective,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
            estimate = result.transformation.copy()
        distances, _ = self.tree.query(transform(estimate, source), workers=1)
        good = distances < 1.5
        fitness = float(good.mean())
        rmse = float(np.sqrt(np.mean(distances[good] ** 2))) if good.any() else float('inf')
        accepted = fitness >= 0.25 and rmse < 0.8 and np.isfinite(estimate).all()
        return Registration(estimate, fitness, rmse, accepted)
