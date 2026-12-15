"""Sensor-only rotation calibration and relative-time deskewing."""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


class RotationCalibration:
    """Solve R_lidar_imu from independent angular increments (Wahba problem).

    Refuse to claim a solution when motion only excites one axis. Translation is
    not observable from angular increments and is never fabricated here.
    """

    def __init__(self):
        self.pairs = deque(maxlen=250)
        self.rotation = None
        self.singular_values = []

    def add(self, imu_increment, lidar_increment):
        if 0.002 < np.linalg.norm(imu_increment) < 0.3 and np.linalg.norm(lidar_increment) < 0.3:
            self.pairs.append((imu_increment, lidar_increment))
        if len(self.pairs) < 30:
            return
        a, b = np.array(self.pairs).transpose(1, 0, 2)
        u, s, vt = np.linalg.svd(b.T @ a)
        self.singular_values = s.tolist()
        if s[1] < 0.02 * max(s[0], 1e-12):
            return
        r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        residual = np.linalg.norm(a @ r.T - b, axis=1)
        if np.median(residual) < 0.02:
            self.rotation = r


def deskew(points, relative_times, omega, velocity, header_at_end=True):
    """Constant-twist deskew to scan end using actual relative point times.

    omega and velocity are in LiDAR coordinates. Constant twist is an approximation;
    this does not pretend to be per-point full IMU preintegration.
    """
    times = np.asarray(relative_times)
    if len(times) != len(points) or not np.all(np.isfinite(times)):
        raise ValueError('Invalid per-point timing')
    if times.min() < -1e-6 or times.max() > 0.25:
        raise ValueError('Expected relative seconds within one scan')
    dt = times - times.max()
    rotations = Rotation.from_rotvec(dt[:, None]*omega).as_matrix()
    return np.einsum('nij,nj->ni', rotations, points) + dt[:, None]*velocity
