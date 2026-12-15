"""Standalone LIO extraction, receipt-order replay, and report command line."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .data import extract
from .evaluation import evaluate
from .paths import default_config, package_share
from .versions import create_estimator, load_config

ROOT = package_share()

def run(cache, run_id, limit=None, config_path=None, output_root=None):
    """Replay extracted sensor data and save causal estimator states.

    ``references.npz`` is intentionally not opened here.  Reference data only
    enters later through :func:`evaluation.evaluate`.
    """
    cache = Path(cache).resolve()
    config_path = Path(config_path) if config_path else default_config()
    config = load_config(config_path)
    # Critical boundary: no references.npz is opened before evaluate().
    data = np.load(cache / 'sensors.npz')
    meta = json.loads((cache / 'metadata.json').read_text())
    points = np.memmap(cache / 'points.bin', dtype='<f4', mode='r').reshape(-1, 4)
    output_root = Path(output_root or Path.cwd() / 'lio_slam_results')
    output = output_root / cache.name / run_id
    output.mkdir(parents=True, exist_ok=False)
    estimator = create_estimator(config)
    available = []
    processed = 0
    start = time.perf_counter()
    offset = meta['clock_offsets_s']['imu']
    for arrival, kind, index in data['events']:
        i = int(index)
        if int(kind) == 0:
            row = data['imu'][i]
            if i >= 20:
                estimator.add_imu(row[0] + offset, row[2:5], row[5:8])
        else:
            if limit is not None and processed >= limit:
                break
            row = data['scans'][i]
            first, length = int(row[2]), int(row[3])
            scan = np.array(points[first:first + length], dtype=float)
            record = estimator.process(row[0], scan[:, :3], scan[:, 3])
            processed += 1
            if record is not None:
                available.append(max(row[0], arrival) + record['processing_s'])
            if processed % 100 == 0:
                print(f'LIO {cache.name}: {processed} scans, {estimator.rejected} rejected', flush=True)
    if not estimator.history:
        raise RuntimeError('No valid LIO states produced')
    graph_start = time.perf_counter()
    optimized = estimator.optimize()
    graph_time = time.perf_counter() - graph_start
    h = estimator.history
    np.savez(output / 'states.npz',
             stamps=np.array([s['stamp'] for s in h]),
             availability=np.maximum.accumulate(available),
             poses=np.array([s['pose'] for s in h]),
             velocities=np.array([s['velocity'] for s in h]),
             omegas=np.array([s['omega'] for s in h]),
             measurement_stamps=np.array([s['measurement_stamp'] for s in h]),
             processing_s=np.array([s['processing_s'] for s in h]),
             accepted=np.array([s['accepted'] for s in h]),
             fitness=np.array([s['fitness'] for s in h]),
             registration_rmse=np.array([s['rmse'] for s in h]),
             accel_aided=np.array([s['accel_aided'] for s in h]),
             gyro_biases=np.array([s['gyro_bias'] for s in h]),
             accel_biases=np.array([s['accel_bias'] for s in h]),
             fixed_lag_applied=np.array([
                 s.get('fixed_lag_applied', False) for s in h]),
             fixed_lag_window=np.array([
                 s.get('fixed_lag_window', 0) for s in h]),
             optimized=np.array(optimized) if optimized is not None else np.empty((0, 4, 4)))
    (output / 'calibration_history.json').write_text(json.dumps([
        dict(stamp=s['stamp'], imu_aided=s['imu_aided'], accel_aided=s['accel_aided'],
             gyro_bias=s['gyro_bias'].tolist(), accel_bias=s['accel_bias'].tolist(),
             rotation=None if s['calibration_rotation'] is None else s['calibration_rotation'].tolist())
        for s in h]))
    times = np.array([s['processing_s'] for s in h]) * 1000
    runtime = dict(scans=processed, states=len(h), rejected_scans=estimator.rejected,
                   imu_aided_scans=sum(s['imu_aided'] for s in h), keyframes=len(estimator.keyframes),
                   accel_aided_scans=estimator.accel_aided,
                   bias_updates=estimator.bias_updates,
                   inertial_factors=len(estimator.inertial_factors),
                   loop_closures=len(estimator.loops), loops=estimator.loops,
                   wall_runtime_s=time.perf_counter() - start,
                   graph_optimization_s=graph_time,
                   graph=estimator.graph_diagnostics,
                   scan_time_ms=dict(mean=float(times.mean()), p95=float(np.percentile(times, 95)),
                                     maximum=float(times.max())),
                   timing_model='isolated per-scan compute; live queue delays excluded')
    (output / 'runtime.json').write_text(json.dumps(runtime, indent=2))
    source_dir = Path(__file__).resolve().parent
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_dir.glob('*.py')
    }
    (output / 'configuration.json').write_text(json.dumps(dict(
        settings=config, cache=str(cache), input_source=meta['source'],
        source_hashes=sources, imu_offset_s=offset,
        sensor_only='yes; reference file not opened during replay',
        replay_order='bag receipt order'), indent=2))
    print('LIO replay complete:', output, flush=True)
    return output


def main():
    """Command-line interface for extraction, replay, and evaluation."""
    parser = argparse.ArgumentParser(description='Standalone LocBench V4/V5 LIO pipeline')
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('extract', help='Extract LiDAR/IMU/reference from ROS 2 MCAP')
    p.add_argument('bag')
    p.add_argument('output')
    p = subs.add_parser('run', help='Replay LIO from extracted cache; no reference access')
    p.add_argument('cache')
    p.add_argument('--run-id', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--config', default=str(default_config()))
    p.add_argument('--output-root', default='lio_slam_results')
    p = subs.add_parser('report', help='Evaluate a saved run against reference')
    p.add_argument('cache')
    p.add_argument('run_dir')
    p = subs.add_parser('all', help='Replay then report; extracted cache is required')
    p.add_argument('cache')
    p.add_argument('--run-id', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--config', default=str(default_config()))
    p.add_argument('--output-root', default='lio_slam_results')
    args = parser.parse_args()
    if args.command == 'extract':
        cfg = load_config(default_config())
        extract(args.bag, args.output, cfg['lidar_topic'], cfg['imu_topic'], cfg['reference_topic'])
    elif args.command == 'run':
        run(args.cache, args.run_id, args.limit, args.config, args.output_root)
    elif args.command == 'report':
        print(json.dumps(evaluate(args.cache, args.run_dir), indent=2))
    else:
        destination = run(
            args.cache,
            args.run_id,
            args.limit,
            args.config,
            args.output_root,
        )
        print(json.dumps(evaluate(args.cache, destination), indent=2))


if __name__ == '__main__':
    main()
