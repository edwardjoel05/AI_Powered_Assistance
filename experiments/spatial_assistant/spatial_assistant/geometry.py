"""Optical coordinates: x right, y down, z forward. T_a_b maps b into a."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def inverse(T: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = T[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ T[:3, 3]
    return result


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def pose_vector(T: np.ndarray) -> np.ndarray:
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()]


def vector_pose(v: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = v[:3]
    T[:3, :3] = Rotation.from_rotvec(v[3:]).as_matrix()
    return T


def project_depth(depth: np.ndarray, K: np.ndarray, stride: int = 4):
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0.15) & (z < 10)
    points = np.stack(((u-K[0, 2])*z/K[0, 0], (v-K[1, 2])*z/K[1, 1], z), axis=-1)
    return points[valid], u[valid], v[valid]


def bearing_name(point: np.ndarray) -> str:
    angle = float(np.degrees(np.arctan2(point[0], point[2])))
    if abs(angle) > 110:
        return "behind you"
    if angle < -20:
        return "to your left"
    if angle > 20:
        return "to your right"
    return "ahead"
