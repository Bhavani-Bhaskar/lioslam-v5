"""LIO-only causal reference evaluation; reference is opened only here."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def reference_at(ref, grid, max_bracket=.1):
    """Interpolate reference poses onto the evaluation time grid."""
    order = np.argsort(ref[:, 0], kind='stable')
    ref = ref[order]
    _, indices = np.unique(ref[:, 0], return_index=True)
    ref = ref[indices]
    j = np.clip(np.searchsorted(ref[:, 0], grid), 1, len(ref) - 1)
    valid = ((grid >= ref[0, 0]) & (grid <= ref[-1, 0])
             & ((ref[j, 0] - ref[j - 1, 0]) <= max_bracket))
    xyz = np.column_stack([np.interp(grid, ref[:, 0], ref[:, k]) for k in (2, 3, 4)])
    rot = Slerp(ref[:, 0], Rotation.from_quat(ref[:, 5:9]))(
        np.clip(grid, ref[0, 0], ref[-1, 0])).as_matrix()
    poses = np.broadcast_to(np.eye(4), (len(grid), 4, 4)).copy()
    poses[:, :3, :3] = rot
    poses[:, :3, 3] = xyz
    return poses, valid


def predict_at(states, grid, base_lidar, max_age=.5):
    """Predict saved causal states onto the evaluation grid."""
    available = states['availability']
    j = np.searchsorted(available, grid, side='right') - 1
    idx = np.clip(j, 0, len(available) - 1)
    age = grid - states['stamps'][idx]
    valid = (j >= 0) & (age >= 0) & (age <= max_age)
    valid &= grid - states['measurement_stamps'][idx] <= max_age
    poses = states['poses'][idx].copy()
    poses[:, :3, 3] += states['velocities'][idx] * age[:, None]
    poses[:, :3, :3] = poses[:, :3, :3] @ Rotation.from_rotvec(
        states['omegas'][idx] * age[:, None]).as_matrix()
    return poses @ np.linalg.inv(base_lidar), valid


def summary(values):
    """Return common scalar error statistics for an array."""
    values = np.asarray(values)
    return dict(rmse=float(np.sqrt(np.mean(values * values))), mean=float(values.mean()),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(values.max()))


def evaluate(cache, run_dir, hz=60):
    """Evaluate a completed sensor-only run against saved reference odometry."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cache, run_dir = Path(cache), Path(run_dir)
    ref = np.load(cache / 'references.npz')['odom']
    meta = json.loads((cache / 'metadata.json').read_text())
    configuration_path = run_dir / 'configuration.json'
    configuration = (
        json.loads(configuration_path.read_text())
        if configuration_path.exists() else {})
    version_key = configuration.get('settings', {}).get(
        'version', 'locbench_v4_lio')
    version = 'v5' if version_key == 'locbench_v5_lio' else 'v4'
    version_label = version.upper()
    if 'base_lidar' not in meta['mounting']:
        raise ValueError('Missing static base_link -> laser_link TF; cannot compare physical origins')
    base_lidar = np.array(meta['mounting']['base_lidar'])
    if meta['frames']['reference'][1] == 'base_footprint':
        if 'footprint_base' not in meta['mounting']:
            raise ValueError('Missing static base_footprint -> base_link TF')
        base_lidar = np.array(meta['mounting']['footprint_base']) @ base_lidar
    states = np.load(run_dir / 'states.npz')
    scans = np.load(cache / 'sensors.npz')['scans']
    end = min(scans[-1, 0], states['stamps'][-1])
    grid = scans[0, 0] + np.arange(int((end - scans[0, 0]) * hz)) / hz
    truth, reference_valid = reference_at(ref, grid)
    predicted, predicted_valid = predict_at(states, grid, base_lidar)
    valid = reference_valid & predicted_valid
    if not valid.any():
        raise RuntimeError('No overlapping valid reference and predicted samples')
    anchor = int(np.flatnonzero(valid)[0])
    alignment = truth[anchor] @ np.linalg.inv(predicted[anchor])
    predicted = alignment @ predicted
    ids = np.flatnonzero(valid)
    d = predicted[ids, :3, 3] - truth[ids, :3, 3]
    xy = np.linalg.norm(d[:, :2], axis=1)
    xyz = np.linalg.norm(d, axis=1)
    angle = np.degrees(Rotation.from_matrix(
        np.transpose(truth[ids, :3, :3], (0, 2, 1)) @ predicted[ids, :3, :3]).magnitude())
    yaw_est = np.arctan2(predicted[ids, 1, 0], predicted[ids, 0, 0])
    yaw_ref = np.arctan2(truth[ids, 1, 0], truth[ids, 0, 0])
    yaw = np.abs(np.degrees(np.arctan2(np.sin(yaw_est - yaw_ref), np.cos(yaw_est - yaw_ref))))
    reference_topic = meta.get('topics', {}).get('reference', '/odom')
    metric = dict(dataset=cache.name, method='lio_slam', estimator_version=version,
                  causal=True, evaluation_hz=hz, reference_topic=reference_topic,
                  samples=int(len(ids)), coverage_percent=float(100 * valid.mean()),
                  xy_m=summary(xy), xyz_m=summary(xyz), orientation_deg=summary(angle),
                  yaw_deg=summary(yaw), endpoint_xy_m=float(xy[-1]),
                  alignment_stamp_s=float(grid[anchor]),
                  alignment='first valid pose rigid transform; no scale or whole-trajectory fit',
                  availability='receipt plus isolated scan compute; queue contention excluded',
                  reference='available /odom reference, not independently certified ground truth')
    (run_dir / 'metrics.json').write_text(json.dumps(metric, indent=2))
    with (run_dir / 'trajectory.csv').open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['stamp', 'pred_x', 'pred_y', 'truth_x', 'truth_y', 'xy_error_m'])
        writer.writerows(zip(grid[ids], predicted[ids, 0, 3], predicted[ids, 1, 3],
                             truth[ids, 0, 3], truth[ids, 1, 3], xy))
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(truth[reference_valid, 0, 3], truth[reference_valid, 1, 3], color='0.65', label='Reference /odom')
    ax.plot(predicted[ids, 0, 3], predicted[ids, 1, 3],
            label=f'Predicted LIO {version_label}')
    ax.axis('equal')
    ax.grid()
    ax.legend()
    ax.set(xlabel='x (m)', ylabel='y (m)',
           title=f'LIO {version_label} trajectory: {cache.name}')
    fig.tight_layout()
    fig.savefig(run_dir / 'trajectories.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(grid[ids] - grid[0], xy, lw=1)
    ax.grid()
    ax.set(xlabel='Time (s)', ylabel='XY error (m)', title='Causal XY error')
    fig.tight_layout()
    fig.savefig(run_dir / 'error_vs_time.png', dpi=150)
    plt.close(fig)
    runtime = json.loads((run_dir / 'runtime.json').read_text())
    report = (f'# Standalone LIO {version_label} report — {cache.name}\n\n'
              f'Input: `{meta["source"]}`. LiDAR + raw IMU only enter the estimator. '
              f'`{reference_topic}` is opened only for this evaluation.\n\n'
              f'XY RMSE: **{metric["xy_m"]["rmse"]:.3f} m**; XYZ RMSE: '
              f'**{metric["xyz_m"]["rmse"]:.3f} m**; orientation RMSE: '
              f'**{metric["orientation_deg"]["rmse"]:.3f}°**; '
              f'coverage: **{metric["coverage_percent"]:.2f}%** '
              f'({metric["samples"]} samples).\n\n'
              f'Processed {runtime["scans"]} scans; {runtime["rejected_scans"]} rejected; '
              f'{runtime["keyframes"]} keyframes; {runtime["loop_closures"]} loop closures. '
              f'Mean scan time {runtime["scan_time_ms"]["mean"]:.1f} ms; '
              f'p95 {runtime["scan_time_ms"]["p95"]:.1f} ms.\n\n'
              '![Predicted and reference trajectories](trajectories.png)\n\n'
              '![XY error over time](error_vs_time.png)\n\n'
              'The plot uses a single first-valid-pose rigid alignment and the recorded static '
              'LiDAR-to-reference mounting. It does not fit the route or use reference poses for '
              'estimation. This is an offline development-recording replay; live ROS throughput '
              'and independent ground-truth accuracy are not certified. Any pose-graph output '
              'is retrospective and is separate from these causal metrics.\n')
    (run_dir / 'report.md').write_text(report)
    return metric
