"""Rigid transformations, with rotation-first tangent vectors."""
import numpy as np
from scipy.spatial.transform import Rotation


def pose(rotation=None, translation=None):
    """Build a homogeneous transform from optional rotation and translation."""
    t = np.eye(4)
    if rotation is not None:
        t[:3, :3] = rotation
    if translation is not None:
        t[:3, 3] = translation
    return t


def skew(x):
    """Return skew-symmetric matrices for one vector or a vector array."""
    x = np.asarray(x)
    z = np.zeros(x.shape[:-1])
    return np.stack([z, -x[..., 2], x[..., 1], x[..., 2], z, -x[..., 0],
                     -x[..., 1], x[..., 0], z], axis=-1).reshape(x.shape[:-1] + (3, 3))


def transform(t, points):
    """Apply homogeneous transform ``t`` to row-wise 3D points."""
    return points @ t[:3, :3].T + t[:3, 3]


def delta(x):
    """Map a rotation-first six-vector to an SE(3) transform."""
    return pose(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:])


def vector(t):
    """Map an SE(3) transform to a rotation-first six-vector."""
    return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]
