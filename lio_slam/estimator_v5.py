"""LocBench V5 fixed-lag extension of the standalone V4 LIO estimator.

V5 preserves V4 scan-to-local-map registration and SO(3) attitude fusion.  It
adds a causal fixed-lag optimizer over pose, velocity, gyroscope bias, and
accelerometer bias.  Only the bounded position correction and optimized biases
feed the causal estimator; retrospective graph corrections never alter the ICP
map.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .estimator import GRAVITY, LioEstimator
from .geometry import delta, vector


class LioEstimatorV5(LioEstimator):
    """V5 LIO estimator with a six-keyframe fixed-lag state window."""

    def __init__(self, config=None):
        super().__init__(config)
        settings = config or {}
        self.window_size = settings.get('v5_window_keyframes', 6)
        self.optimize_stride = settings.get(
            'v5_optimization_stride_keyframes', 5)
        self.max_graph_evaluations = settings.get(
            'v5_max_graph_evaluations', 6)
        self.correction_smoothing_gain = settings.get(
            'v5_correction_smoothing_gain', 0.08)
        self.correction_position_gain = settings.get(
            'v5_correction_position_gain', 0.5)
        self.fixed_lag_states = []
        self.fixed_lag_factors = []
        self.causal_correction = np.eye(4)
        self.applied_correction = np.eye(4)
        self.fixed_lag_runs = []

    def _integrate_with_biases(
            self, start, end, rotation_lidar_imu, gyro_bias, accel_bias):
        values = self._samples(start, end)
        if len(values) < 2 or end - values[-1][0] > 0.05:
            return None
        delta_rotation = np.eye(3)
        delta_velocity = np.zeros(3)
        delta_position = np.zeros(3)
        covered = 0.0
        for first, second in zip(values[:-1], values[1:]):
            dt = min(second[0], end) - max(first[0], start)
            if not 0.0 < dt <= 0.05:
                continue
            omega = rotation_lidar_imu @ (
                0.5 * (first[1] + second[1]) - gyro_bias)
            force = rotation_lidar_imu @ (
                0.5 * (first[2] + second[2]) - accel_bias)
            acceleration_start = delta_rotation @ force
            delta_position += (
                delta_velocity * dt + 0.5 * acceleration_start * dt * dt)
            delta_velocity += acceleration_start * dt
            delta_rotation = delta_rotation @ Rotation.from_rotvec(
                omega * dt).as_matrix()
            covered += dt
        duration = end - start
        if duration <= 0.0 or covered < 0.8 * duration:
            return None
        return dict(
            dt=duration,
            rotation=delta_rotation,
            velocity=delta_velocity,
            position=delta_position,
            coverage=covered / duration,
        )

    def _linearized_factor(
            self, start, end, rotation_lidar_imu, gyro_bias, accel_bias):
        """Numerically linearize an IMU factor around its current biases."""
        base = self._integrate_with_biases(
            start, end, rotation_lidar_imu, gyro_bias, accel_bias)
        if base is None:
            return None
        epsilon = 1e-4
        jacobian_rotation_gyro = np.zeros((3, 3))
        jacobian_velocity_gyro = np.zeros((3, 3))
        jacobian_position_gyro = np.zeros((3, 3))
        jacobian_velocity_accel = np.zeros((3, 3))
        jacobian_position_accel = np.zeros((3, 3))
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = epsilon
            gyro = self._integrate_with_biases(
                start, end, rotation_lidar_imu, gyro_bias + step, accel_bias)
            accel = self._integrate_with_biases(
                start, end, rotation_lidar_imu, gyro_bias, accel_bias + step)
            if gyro is None or accel is None:
                return None
            jacobian_rotation_gyro[:, axis] = Rotation.from_matrix(
                base['rotation'].T @ gyro['rotation']).as_rotvec() / epsilon
            jacobian_velocity_gyro[:, axis] = (
                gyro['velocity'] - base['velocity']) / epsilon
            jacobian_position_gyro[:, axis] = (
                gyro['position'] - base['position']) / epsilon
            jacobian_velocity_accel[:, axis] = (
                accel['velocity'] - base['velocity']) / epsilon
            jacobian_position_accel[:, axis] = (
                accel['position'] - base['position']) / epsilon
        base.update(
            bg0=gyro_bias.copy(),
            ba0=accel_bias.copy(),
            jr_bg=jacobian_rotation_gyro,
            jv_bg=jacobian_velocity_gyro,
            jp_bg=jacobian_position_gyro,
            jv_ba=jacobian_velocity_accel,
            jp_ba=jacobian_position_accel,
        )
        return base

    def add_keyframe(self, stamp, scan):
        """Add a V4 keyframe and its V5 bias-linearized inertial factor."""
        previous_stamp = (
            self.keyframes[-1]['stamp'] if self.keyframes else None)
        rotation_lidar_imu = self.calibration.rotation
        factor = None
        if previous_stamp is not None and rotation_lidar_imu is not None:
            factor = self._linearized_factor(
                previous_stamp,
                stamp,
                rotation_lidar_imu,
                self.gyro_bias,
                self.accel_bias,
            )
        super().add_keyframe(stamp, scan)
        raw_pose = self.keyframes[-1]['pose'].copy()
        self.fixed_lag_states.append(dict(
            stamp=float(stamp),
            raw_pose=raw_pose,
            pose=raw_pose.copy(),
            velocity=self.velocity.copy(),
            gyro_bias=self.gyro_bias.copy(),
            accel_bias=self.accel_bias.copy(),
        ))
        if factor is not None:
            self.fixed_lag_factors.append((
                len(self.fixed_lag_states) - 2,
                len(self.fixed_lag_states) - 1,
                factor,
            ))
        if (len(self.fixed_lag_states) >= 3 and
                len(self.fixed_lag_states) % self.optimize_stride == 0):
            self._optimize_fixed_lag()

    @staticmethod
    def _decode(values, bases):
        rows = values.reshape(len(bases), 15)
        poses = [
            delta(row[:6]) @ base['raw_pose']
            for row, base in zip(rows, bases)
        ]
        velocities = np.array([
            base['velocity'] + row[6:9]
            for row, base in zip(rows, bases)
        ])
        gyro_biases = np.array([
            base['gyro_bias'] + row[9:12]
            for row, base in zip(rows, bases)
        ])
        accel_biases = np.array([
            base['accel_bias'] + row[12:15]
            for row, base in zip(rows, bases)
        ])
        return poses, velocities, gyro_biases, accel_biases

    def _optimize_fixed_lag(self):
        end = len(self.fixed_lag_states)
        start = max(0, end - self.window_size)
        bases = self.fixed_lag_states[start:end]
        node_count = len(bases)
        factors = [
            (first - start, second - start, preintegration)
            for first, second, preintegration in self.fixed_lag_factors
            if start <= first and second < end
        ]
        if len(factors) < 2:
            return
        anchor = bases[0]

        def residual(values):
            poses, velocities, gyro_biases, accel_biases = self._decode(
                values, bases)
            output = []
            prior_pose = vector(np.linalg.inv(anchor['pose']) @ poses[0])
            output.extend(
                np.array([40., 40., 40., 30., 30., 30.]) * prior_pose)
            output.extend(8.0 * (velocities[0] - anchor['velocity']))
            output.extend(30.0 * (gyro_biases[0] - anchor['gyro_bias']))
            output.extend(15.0 * (accel_biases[0] - anchor['accel_bias']))
            for local_first, local_second, preintegration in factors:
                raw_between = (
                    np.linalg.inv(bases[local_first]['raw_pose']) @
                    bases[local_second]['raw_pose'])
                predicted = (
                    np.linalg.inv(poses[local_first]) @ poses[local_second])
                lidar_error = vector(np.linalg.inv(raw_between) @ predicted)
                output.extend(
                    np.array([10., 10., 10., 5., 5., 5.]) * lidar_error)

                delta_gyro_bias = (
                    gyro_biases[local_first] - preintegration['bg0'])
                delta_accel_bias = (
                    accel_biases[local_first] - preintegration['ba0'])
                corrected_rotation = (
                    preintegration['rotation'] @ Rotation.from_rotvec(
                        preintegration['jr_bg'] @ delta_gyro_bias).as_matrix())
                corrected_velocity = (
                    preintegration['velocity'] +
                    preintegration['jv_bg'] @ delta_gyro_bias +
                    preintegration['jv_ba'] @ delta_accel_bias)
                corrected_position = (
                    preintegration['position'] +
                    preintegration['jp_bg'] @ delta_gyro_bias +
                    preintegration['jp_ba'] @ delta_accel_bias)
                rotation_first = poses[local_first][:3, :3]
                dt = preintegration['dt']
                rotation_error = Rotation.from_matrix(
                    corrected_rotation.T @ rotation_first.T @
                    poses[local_second][:3, :3]).as_rotvec()
                velocity_error = (
                    rotation_first.T @ (
                        velocities[local_second] - velocities[local_first] -
                        GRAVITY * dt) - corrected_velocity)
                position_error = (
                    rotation_first.T @ (
                        poses[local_second][:3, 3] -
                        poses[local_first][:3, 3] -
                        velocities[local_first] * dt -
                        0.5 * GRAVITY * dt * dt) - corrected_position)
                output.extend(2.0 * rotation_error)
                output.extend(0.35 * velocity_error)
                output.extend(0.5 * position_error)
                output.extend(20.0 * (
                    gyro_biases[local_second] - gyro_biases[local_first]))
                output.extend(5.0 * (
                    accel_biases[local_second] - accel_biases[local_first]))
            return np.asarray(output)

        rows = 15 + 21 * len(factors)
        sparsity = lil_matrix((rows, 15 * node_count), dtype=int)
        sparsity[:15, :15] = 1
        row = 15
        for first, second, _ in factors:
            sparsity[row:row + 21, 15 * first:15 * (first + 1)] = 1
            sparsity[row:row + 21, 15 * second:15 * (second + 1)] = 1
            row += 21
        initial = np.zeros(15 * node_count)
        before = residual(initial)
        result = least_squares(
            residual,
            initial,
            jac_sparsity=sparsity,
            loss='huber',
            f_scale=0.5,
            max_nfev=self.max_graph_evaluations,
        )
        if not np.all(np.isfinite(result.x)):
            return
        poses, velocities, gyro_biases, accel_biases = self._decode(
            result.x, bases)
        for local, state in enumerate(bases):
            state['pose'] = poses[local]
            state['velocity'] = velocities[local]
            state['gyro_bias'] = gyro_biases[local]
            state['accel_bias'] = accel_biases[local]
        latest = bases[-1]
        self.causal_correction = np.eye(4)
        self.causal_correction[:3, 3] = self.correction_position_gain * (
            latest['pose'][:3, 3] - latest['raw_pose'][:3, 3])
        if np.linalg.norm(latest['gyro_bias']) < 0.2:
            self.gyro_bias = latest['gyro_bias'].copy()
        if np.linalg.norm(latest['accel_bias']) < 1.0:
            self.accel_bias = latest['accel_bias'].copy()
        self.fixed_lag_runs.append(dict(
            keyframe=end - 1,
            nodes=node_count,
            factors=len(factors),
            initial_cost=float(0.5 * before @ before),
            final_cost=float(result.cost),
            evaluations=int(result.nfev),
            converged=bool(result.success),
        ))

    def process(self, stamp, points, point_times=None):
        """Run V4 and apply the smoothed V5 fixed-lag position correction."""
        record = super().process(stamp, points, point_times)
        if record is None:
            return None
        correction_error = (
            self.causal_correction @ np.linalg.inv(self.applied_correction))
        self.applied_correction = (
            delta(self.correction_smoothing_gain * vector(correction_error)) @
            self.applied_correction)
        record['pose'] = self.applied_correction @ record['pose']
        record['velocity'] = (
            self.applied_correction[:3, :3] @ record['velocity'])
        record['gyro_bias'] = self.gyro_bias.copy()
        record['accel_bias'] = self.accel_bias.copy()
        record['fixed_lag_applied'] = bool(self.fixed_lag_runs)
        record['fixed_lag_window'] = min(
            self.window_size, len(self.fixed_lag_states))
        return record

    def optimize(self):
        """Finish the fixed-lag graph, then run V4 retrospective optimization."""
        if len(self.fixed_lag_states) >= 3:
            self._optimize_fixed_lag()
        fixed_lag = dict(
            available=bool(self.fixed_lag_runs),
            window_size=self.window_size,
            stride_keyframes=self.optimize_stride,
            runs=len(self.fixed_lag_runs),
            latest=(
                None if not self.fixed_lag_runs else self.fixed_lag_runs[-1]),
        )
        batch = super().optimize()
        batch_diagnostics = self.graph_diagnostics
        self.graph_diagnostics = dict(
            fixed_lag=fixed_lag,
            retrospective_batch=batch_diagnostics,
        )
        return batch
