"""Standalone, readable port of the LocBench V4 LIO estimator.

Only LiDAR and IMU reach this estimator. Reference odometry is never imported here.
The pose is of the LiDAR in an arbitrary local origin, not a global/map pose.
"""
from collections import deque
import time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from .geometry import transform, vector, delta
from .sensors import RotationCalibration, deskew
from .registration import cloud, LocalMapICP, loop_icp


GRAVITY = np.array([0.0, 0.0, -9.80665])


class LioEstimator:
    """Maintain causal V4 LIO state, local keyframe map, and factor graph."""

    attitude_lidar_gain = 0.45

    def __init__(self, config=None):
        self.settings = config or {}
        self.source_voxel = self.settings.get('source_voxel_m', .3)
        self.map_voxel = self.settings.get('map_voxel_m', .3)
        self.nearby_keyframes = self.settings.get('nearby_keyframes', 8)
        self.recent_keyframes = self.settings.get('recent_keyframes', 4)
        self.nearby_radius = self.settings.get('nearby_radius_m', 30.)
        self.keyframe_translation = self.settings.get('keyframe_translation_m', 2.)
        self.keyframe_rotation = self.settings.get('keyframe_rotation_rad', .15)
        self.keyframe_timeout = self.settings.get('keyframe_timeout_s', 3.)
        self.icp_correspondence = self.settings.get('icp_correspondence_m', [1.2, .5])
        self.icp_huber = self.settings.get('icp_huber_m', .15)
        deskew_enabled = self.settings.get('deskew', False)
        self.deskew_enabled = deskew_enabled
        self.t = np.eye(4)
        self.velocity = np.zeros(3)
        self.previous_time = None
        self.calibration = RotationCalibration()
        self.imu = deque(maxlen=2000)
        self.history = []
        self.keyframes = []
        self.edges = []
        self.loops = []
        self.scans = 0
        self.rejected = 0
        self.last_omega = np.zeros(3)
        self.last_measurement = None
        self.map_signature = None
        self.map_backend = None
        self.map_anchor = None
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
        self.bias_updates = 0
        self.inertial_factors = []
        self.accel_aided = 0
        self.graph_diagnostics = {}
        self.fused_rotation = np.eye(3)

    def add_imu(self, stamp, omega, acceleration):
        """Store a finite, time-ordered IMU sample in the rolling buffer."""
        if np.all(np.isfinite(omega)) and np.all(np.isfinite(acceleration)):
            if not self.imu or stamp > self.imu[-1][0]:
                self.imu.append((stamp, np.array(omega), np.array(acceleration)))

    def motion(self, start, end):
        """LocBench V2 SO(3) gyro increment integration."""
        values = [v for v in self.imu if start - .04 <= v[0] <= end]
        if len(values) < 2 or end - values[-1][0] > .05:
            return np.zeros(3), False
        rot = np.eye(3)
        covered = 0.
        for a, b in zip(values[:-1], values[1:]):
            dt = min(b[0], end) - max(a[0], start)
            if 0 < dt <= .05:
                rot = rot @ Rotation.from_rotvec(.5 * (a[1] + b[1]) * dt).as_matrix()
                covered += dt
        return Rotation.from_matrix(rot).as_rotvec(), covered >= .8 * (end - start)

    def _samples(self, start, end):
        """Return IMU samples that overlap a LiDAR integration interval."""
        return [value for value in self.imu if start - 0.04 <= value[0] <= end]

    def preintegrate(self, start, end, rotation_lidar_imu=None, use_bias=True):
        """Preintegrate IMU rotation, velocity, and position in the start frame."""
        values = self._samples(start, end)
        if len(values) < 2 or end - values[-1][0] > 0.05:
            return None
        rli = np.eye(3) if rotation_lidar_imu is None else rotation_lidar_imu
        dr = np.eye(3)
        dv = np.zeros(3)
        dp = np.zeros(3)
        covered = 0.0
        for first, second in zip(values[:-1], values[1:]):
            dt = min(second[0], end) - max(first[0], start)
            if not 0 < dt <= 0.05:
                continue
            gyro_bias = self.gyro_bias if use_bias else np.zeros(3)
            accel_bias = self.accel_bias if use_bias else np.zeros(3)
            omega = rli @ (0.5 * (first[1] + second[1]) - gyro_bias)
            specific_force = rli @ (0.5 * (first[2] + second[2]) - accel_bias)
            acceleration_start = dr @ specific_force
            dp += dv * dt + 0.5 * acceleration_start * dt * dt
            dv += acceleration_start * dt
            dr = dr @ Rotation.from_rotvec(omega * dt).as_matrix()
            covered += dt
        duration = end - start
        if duration <= 0 or covered < 0.8 * duration:
            return None
        return dict(dt=duration, rotation=dr, velocity=dv, position=dp,
                    calibrated=rotation_lidar_imu is not None,
                    coverage=covered / duration)

    def _update_biases(self, start, end, pose_world_lidar, measured_acceleration):
        """Learn IMU biases only when both LiDAR and IMU indicate low dynamics."""
        values = self._samples(start, end)
        if len(values) < 3:
            return
        gyro = np.array([value[1] for value in values])
        accel = np.array([value[2] for value in values])
        mean_gyro = gyro.mean(axis=0)
        mean_accel = accel.mean(axis=0)
        if (np.linalg.norm(mean_gyro - self.gyro_bias) > 0.035 or
                abs(np.linalg.norm(mean_accel) - 9.80665) > 0.14 or
                np.linalg.norm(measured_acceleration) > 0.45):
            return
        rli = self.calibration.rotation
        if rli is None:
            expected = np.array([0.0, 0.0, 9.80665])
        else:
            expected_lidar = pose_world_lidar[:3, :3].T @ (-GRAVITY)
            expected = rli.T @ expected_lidar
        rate = 0.01 if self.bias_updates < 50 else 0.002
        self.gyro_bias = (1.0 - rate) * self.gyro_bias + rate * mean_gyro
        candidate = mean_accel - expected
        if np.linalg.norm(candidate) < 1.0:
            self.accel_bias = (1.0 - rate) * self.accel_bias + rate * candidate
        self.bias_updates += 1

    def select_map(self):
        """Select 8 nearby plus 4 recent keyframes; cache in anchor coordinates."""
        n = len(self.keyframes)
        recent = list(range(max(0, n - self.nearby_keyframes), n))
        if n > self.nearby_keyframes:
            distances = np.array([np.linalg.norm(k['pose'][:3, 3] - self.t[:3, 3])
                                  for k in self.keyframes])
            nearest = [int(i) for i in np.argsort(distances)[:self.nearby_keyframes]
                       if distances[i] < self.nearby_radius]
            recent = sorted(set(nearest + list(range(max(0, n - self.recent_keyframes), n))))
        signature = tuple(recent)
        if signature != self.map_signature:
            self.map_anchor = self.keyframes[recent[-1]]['pose'].copy()
            inverse = np.linalg.inv(self.map_anchor)
            pts = np.vstack([transform(inverse @ self.keyframes[i]['pose'],
                                       self.keyframes[i]['points']) for i in recent])
            target = np.asarray(cloud(pts, self.map_voxel).points)
            self.map_backend = LocalMapICP(target, self.icp_correspondence, self.icp_huber)
            self.map_signature = signature
        return self.map_backend, self.map_anchor

    def _process_v2(self, stamp, points, point_times=None):
        """Run the unchanged V2 local-map registration path."""
        begin = time.perf_counter()
        self.scans += 1
        keep = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 2) & (np.linalg.norm(points, axis=1) < 60)
        points = points[keep]
        pt = point_times[keep] if point_times is not None else None
        if len(points) < 200 or (self.previous_time is not None and stamp <= self.previous_time):
            self.rejected += 1
            return None
        dt = .1 if self.previous_time is None else stamp - self.previous_time
        increment, imu_ok = self.motion(stamp - dt, stamp)
        rli = self.calibration.rotation
        aided = imu_ok and rli is not None
        omega = rli @ (increment / dt) if aided else self.last_omega.copy()
        if self.deskew_enabled and pt is not None and aided:
            points = deskew(points, pt, omega, self.t[:3, :3].T @ self.velocity)
        scan = np.asarray(cloud(points, self.source_voxel).points)
        if len(scan) < 50:
            self.rejected += 1
            return None
        old = self.t.copy()
        accepted = True
        reg = None
        prior = old.copy()
        prior[:3, 3] += self.velocity * min(dt, .5)
        prior[:3, :3] = old[:3, :3] @ Rotation.from_rotvec(omega * min(dt, .5)).as_matrix()
        if self.keyframes:
            backend, anchor = self.select_map()
            initial = np.linalg.inv(anchor) @ prior
            reg = backend.align(scan, initial)
            correction = np.linalg.inv(initial) @ reg.transform
            accepted = (reg.accepted and np.linalg.norm(correction[:3, 3]) < 3
                        and np.linalg.norm(vector(correction)[:3]) < .5)
            if accepted:
                self.t = anchor @ reg.transform
                relative = np.linalg.inv(old) @ self.t
                if imu_ok:
                    self.calibration.add(increment, Rotation.from_matrix(relative[:3, :3]).as_rotvec())
                omega = Rotation.from_matrix(relative[:3, :3]).as_rotvec() / dt
                measured = (self.t[:3, 3] - old[:3, 3]) / dt
                self.velocity = .5 * self.velocity + .5 * measured
            else:
                self.rejected += 1
                self.t = prior
        if accepted:
            self.last_measurement = stamp
        self.previous_time = stamp
        self.last_omega = omega
        key = not self.keyframes
        if self.keyframes:
            relative = np.linalg.inv(self.keyframes[-1]['pose']) @ self.t
            key = (np.linalg.norm(relative[:3, 3]) > self.keyframe_translation
                   or np.linalg.norm(vector(relative)[:3]) > self.keyframe_rotation
                   or stamp - self.keyframes[-1]['stamp'] > self.keyframe_timeout)
        if key and accepted:
            self.add_keyframe(stamp, scan)
        record = dict(stamp=float(stamp), measurement_stamp=float(self.last_measurement),
                      pose=self.t.copy(), velocity=self.velocity.copy(), omega=omega.copy(),
                      accepted=bool(accepted), imu_aided=bool(aided),
                      fitness=float(reg.fitness if reg else 1),
                      rmse=float(reg.rmse if reg else 0),
                      processing_s=time.perf_counter() - begin,
                      keyframe=max(0, len(self.keyframes) - 1),
                      calibration_rotation=None if rli is None else rli.copy())
        self.history.append(record)
        return record

    def process(self, stamp, points, point_times=None):
        """Run V2 registration, then apply the V4 causal SO(3) fusion layer."""
        previous_time = self.previous_time
        old_pose = self.t.copy()
        old_velocity = self.velocity.copy()
        old_fused_rotation = self.fused_rotation.copy()
        rli = self.calibration.rotation
        pre = None if previous_time is None or rli is None else self.preintegrate(
            previous_time, stamp, rli, use_bias=True)

        record = self._process_v2(stamp, points, point_times)
        if record is None:
            return None

        dt = 0.1 if previous_time is None else stamp - previous_time
        aided = pre is not None and bool(record['imu_aided'])
        lidar_rotation = self.t[:3, :3].copy()
        if aided:
            fused_prior = old_fused_rotation @ pre['rotation']
            if record['accepted']:
                innovation = Rotation.from_matrix(
                    fused_prior.T @ lidar_rotation).as_rotvec()
                self.fused_rotation = fused_prior @ Rotation.from_rotvec(
                    self.attitude_lidar_gain * innovation).as_matrix()
            else:
                self.fused_rotation = fused_prior
            self.accel_aided += 1
        else:
            self.fused_rotation = lidar_rotation

        if record['accepted'] and previous_time is not None and dt > 0.0:
            measured_velocity = (self.t[:3, 3] - old_pose[:3, 3]) / dt
            measured_acceleration = (measured_velocity - old_velocity) / dt
            self._update_biases(previous_time, stamp, self.t, measured_acceleration)

        output_pose = record['pose'].copy()
        output_pose[:3, :3] = self.fused_rotation
        record['pose'] = output_pose
        record['omega'] = Rotation.from_matrix(
            old_fused_rotation.T @ self.fused_rotation).as_rotvec() / max(dt, 1e-6)
        record['accel_aided'] = bool(aided)
        record['gyro_bias'] = self.gyro_bias.copy()
        record['accel_bias'] = self.accel_bias.copy()
        record['calibration_rotation'] = (
            None if self.calibration.rotation is None else self.calibration.rotation.copy())
        return record

    def _add_keyframe_v2(self, stamp, scan):
        """Copied from LocBench V1: odometry edges and geometrically checked loops."""
        j = len(self.keyframes)
        if j:
            last = self.keyframes[-1]
            z = np.linalg.inv(last['pose']) @ self.t
            inc, ok = self.motion(last['stamp'], stamp)
            imu_r = None
            if ok and self.calibration.rotation is not None:
                imu_r = Rotation.from_rotvec(self.calibration.rotation @ inc).as_matrix()
            self.edges.append((j - 1, j, z, False, imu_r))
        candidates = [(np.linalg.norm(k['pose'][:3, 3] - self.t[:3, 3]), i)
                      for i, k in enumerate(self.keyframes)
                      if stamp - k['stamp'] > 30 and j - i > 10]
        if candidates:
            distance, i = min(candidates)
            if distance < 4:
                k = self.keyframes[i]
                guess = np.linalg.inv(k['pose']) @ self.t
                reg = loop_icp(scan, k['points'], guess, iterations=30)
                error = np.linalg.inv(guess) @ reg.transform
                if (reg.accepted and reg.fitness > .7 and reg.rmse < .25
                        and np.linalg.norm(error[:3, 3]) < 1.5
                        and np.linalg.norm(vector(error)[:3]) < .15):
                    self.edges.append((i, j, reg.transform, True, None))
                    self.loops.append(dict(source=i, target=j, fitness=reg.fitness, rmse=reg.rmse))
        self.keyframes.append(dict(stamp=stamp, pose=self.t.copy(), points=scan.copy()))

    def add_keyframe(self, stamp, scan):
        """Create the V2 keyframe and attach a V4 IMU preintegration factor."""
        previous_stamp = self.keyframes[-1]['stamp'] if self.keyframes else None
        rli = self.calibration.rotation
        pre = None if previous_stamp is None else self.preintegrate(
            previous_stamp, stamp, rli)
        self._add_keyframe_v2(stamp, scan)
        self.keyframes[-1]['velocity'] = self.velocity.copy()
        self.keyframes[-1]['gyro_bias'] = self.gyro_bias.copy()
        self.keyframes[-1]['accel_bias'] = self.accel_bias.copy()
        if pre is not None:
            self.inertial_factors.append(
                (len(self.keyframes) - 2, len(self.keyframes) - 1, pre))

    def optimize(self):
        """Optimize LiDAR and IMU keyframe factors without changing causal state."""
        if len(self.keyframes) < 3 or len(self.inertial_factors) < 2:
            self.graph_diagnostics = dict(
                available=False, reason='insufficient keyframes or IMU factors')
            return None
        base = [k['pose'].copy() for k in self.keyframes]
        base_velocity = np.array([k.get('velocity', np.zeros(3)) for k in self.keyframes])
        n = len(base)

        def states(x):
            values = x.reshape(n - 1, 9)
            poses = [base[0]] + [delta(row[:6]) @ base[i + 1]
                                     for i, row in enumerate(values)]
            velocities = np.vstack([base_velocity[0],
                                    base_velocity[1:] + values[:, 6:9]])
            return poses, velocities

        def residual(x):
            poses, velocities = states(x)
            out = []
            for i, j, measurement, loop, _ in self.edges:
                predicted = np.linalg.inv(poses[i]) @ poses[j]
                error = vector(np.linalg.inv(measurement) @ predicted)
                weight = np.array([8.0, 8.0, 8.0, 3.0, 3.0, 3.0])
                if loop:
                    weight *= 1.5
                out.extend(weight * error)
            for i, j, pre in self.inertial_factors:
                ri = poses[i][:3, :3]
                dt = pre['dt']
                rotation_error = Rotation.from_matrix(
                    pre['rotation'].T @ ri.T @ poses[j][:3, :3]).as_rotvec()
                velocity_error = (ri.T @
                    (velocities[j] - velocities[i] - GRAVITY * dt) - pre['velocity'])
                position_error = ri.T @ (
                    poses[j][:3, 3] - poses[i][:3, 3] - velocities[i] * dt -
                    0.5 * GRAVITY * dt * dt) - pre['position']
                confidence = 1.0 if pre['calibrated'] else 0.2
                out.extend(confidence * 2.0 * rotation_error)
                out.extend(confidence * 0.35 * velocity_error)
                out.extend(confidence * 0.5 * position_error)
            return np.asarray(out)

        rows = 6 * len(self.edges) + 9 * len(self.inertial_factors)
        sparsity = lil_matrix((rows, 9 * (n - 1)), dtype=int)
        row = 0
        for i, j, *_ in self.edges:
            for node in (i, j):
                if node:
                    sparsity[row:row + 6, 9 * (node - 1):9 * node] = 1
            row += 6
        for i, j, _ in self.inertial_factors:
            for node in (i, j):
                if node:
                    sparsity[row:row + 9, 9 * (node - 1):9 * node] = 1
            row += 9
        initial = np.zeros(9 * (n - 1))
        before = residual(initial)
        result = least_squares(residual, initial, jac_sparsity=sparsity,
                               loss='huber', f_scale=.5, max_nfev=30)
        if not np.all(np.isfinite(result.x)):
            self.graph_diagnostics = dict(available=False, reason=result.message)
            return None
        optimized, _ = states(result.x)
        self.graph_diagnostics = dict(
            available=True, nodes=n, lidar_factors=len(self.edges),
            imu_factors=len(self.inertial_factors), loop_factors=len(self.loops),
            initial_cost=float(0.5 * before @ before), final_cost=float(result.cost),
            evaluations=int(result.nfev), converged=bool(result.success),
            message=result.message)
        return [optimized[record['keyframe']] @ np.linalg.inv(base[record['keyframe']]) @ record['pose']
                for record in self.history]
