"""Animated 2D viewer for saved trajectories or live ROS odometry topics.

Saved playback follows the original timestamps, multiplied by the requested
speed. For example, ``--speed 2`` displays two recorded seconds per real
second. The axes are fixed to the complete route so the plot does not jump or
clip while the lines grow.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

from .paths import bundled_trajectory



def make_plot(title, require_gui=True):
    """Create the common plot and, when possible, maximize its GUI window."""
    import matplotlib.pyplot as plt
    if require_gui and plt.get_backend().lower() == 'agg':
        raise RuntimeError('No interactive Matplotlib display is available; run on the Ubuntu desktop with a GUI backend')
    fig, ax = plt.subplots(figsize=(15, 8.5))
    pred, = ax.plot([], [], color='tab:blue', lw=2, label='Predicted LIO')
    truth, = ax.plot([], [], color='tab:orange', lw=1.5, label='Reference /odom')
    ax.set(xlabel='x (m)', ylabel='y (m)', title=title)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)
    ax.legend(loc='best')
    fig.tight_layout()
    if require_gui:
        try:
            window = plt.get_current_fig_manager().window
            if hasattr(window, 'showMaximized'):
                window.showMaximized()
            elif hasattr(window, 'attributes'):
                window.attributes('-zoomed', True)
        except Exception:
            pass  # The requested figure size still works on other GUI backends.
    return fig, ax, pred, truth


def redraw(ax, predicted_line, reference_line, px, py, tx, ty, autoscale=True):
    """Replace line data and optionally resize axes around current points."""
    predicted_line.set_data(px, py)
    reference_line.set_data(tx, ty)
    if autoscale and (len(px) or len(tx)):
        xx = list(px) + list(tx)
        yy = list(py) + list(ty)
        xmin, xmax, ymin, ymax = min(xx), max(xx), min(yy), max(yy)
        margin = max(2.0, .06 * max(xmax - xmin, ymax - ymin))
        ax.set_xlim(xmin - margin, xmax + margin)
        ax.set_ylim(ymin - margin, ymax + margin)
    return predicted_line, reference_line


def view_file(csv_file, speed=1., interval_ms=50, gif=None):
    """Animate an evaluator-generated CSV at ``speed`` times real time."""
    if gif:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    with Path(csv_file).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('No valid trajectory samples in CSV')
    stamps = np.array([float(r['stamp']) for r in rows])
    px = np.array([float(r['pred_x']) for r in rows])
    py = np.array([float(r['pred_y']) for r in rows])
    tx = np.array([float(r['truth_x']) for r in rows])
    ty = np.array([float(r['truth_y']) for r in rows])
    fig, ax, predicted, reference = make_plot('LIO trajectory building from saved run', require_gui=not gif)
    # Reserve the entire route before animation. Incremental autoscaling made
    # large trajectories appear clipped or jump around as the path grew.
    all_x = np.concatenate((px, tx))
    all_y = np.concatenate((py, ty))
    margin = max(2.0, .06 * max(np.ptp(all_x), np.ptp(all_y)))
    ax.set_xlim(float(np.min(all_x) - margin), float(np.max(all_x) + margin))
    ax.set_ylim(float(np.min(all_y) - margin), float(np.max(all_y) + margin))
    start = stamps[0]

    def update(frame):
        elapsed = frame * interval_ms * .001 * speed
        n = min(len(rows), int(np.searchsorted(stamps, start + elapsed, side='right')))
        ax.set_title(f'LIO trajectory | replay {elapsed:.1f}s | {n}/{len(rows)} points | {speed:g}×')
        return redraw(ax, predicted, reference, px[:n], py[:n], tx[:n], ty[:n], autoscale=False)

    frames = max(1, int(np.ceil((stamps[-1] - start) / (interval_ms * .001 * speed))) + 1)
    animation = FuncAnimation(fig, update, frames=frames if gif else None,
                              interval=interval_ms, cache_frame_data=False)
    if gif:
        animation.save(gif, writer=PillowWriter(fps=1000 / interval_ms))
        plt.close(fig)
    else:
        plt.show()
    return animation


def message_pose(msg):
    """Convert a ROS Odometry pose field into a 4x4 transform matrix."""
    from scipy.spatial.transform import Rotation
    from .geometry import pose
    q = msg.pose.pose.orientation
    p = msg.pose.pose.position
    return pose(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [p.x, p.y, p.z])


def view_ros(predicted_topic, reference_topic, metadata, interval_ms=100):
    """Listen to live odometry and grow curves without estimator coupling."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    meta = json.loads(Path(metadata).read_text())
    mounting = meta['mounting']
    if 'base_lidar' not in mounting:
        raise ValueError('metadata.json lacks base_lidar static TF')
    base_lidar = np.array(mounting['base_lidar'])
    if meta['frames']['reference'][1] == 'base_footprint':
        if 'footprint_base' not in mounting:
            raise ValueError('metadata.json lacks footprint_base static TF')
        base_lidar = np.array(mounting['footprint_base']) @ base_lidar
    rclpy.init()
    node = Node('lio_slam_trajectory_viewer')
    predicted = []
    reference = []
    alignment = [None]

    def on_prediction(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        predicted.append((t, message_pose(msg) @ np.linalg.inv(base_lidar)))

    def on_reference(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        reference.append((t, message_pose(msg)))

    node.create_subscription(Odometry, predicted_topic, on_prediction, qos_profile_sensor_data)
    node.create_subscription(Odometry, reference_topic, on_reference, qos_profile_sensor_data)
    fig, ax, pred_line, ref_line = make_plot('Waiting for predicted and reference odometry...')

    def update(_):
        for _ in range(200):
            rclpy.spin_once(node, timeout_sec=0)
        if alignment[0] is None and predicted and reference:
            # Anchor only on a nearly simultaneous pair. No future reference is
            # used by the estimator; this transform changes the display only.
            ptime, ppose = predicted[0]
            candidate = min(reference, key=lambda item: abs(item[0] - ptime))
            if abs(candidate[0] - ptime) <= .1:
                alignment[0] = candidate[1] @ np.linalg.inv(ppose)
            else:
                predicted[:] = predicted[1:]
        if alignment[0] is None:
            ax.set_title(f'Waiting for timestamp match | predicted {len(predicted)} | reference {len(reference)}')
            return pred_line, ref_line
        transformed = [alignment[0] @ item[1] for item in predicted]
        px = [t[0, 3] for t in transformed]
        py = [t[1, 3] for t in transformed]
        tx = [item[1][0, 3] for item in reference]
        ty = [item[1][1, 3] for item in reference]
        ax.set_title(f'Live LIO trajectory | predicted {len(px)} | reference {len(tx)}')
        return redraw(ax, pred_line, ref_line, px, py, tx, ty)

    animation = FuncAnimation(fig, update, interval=interval_ms, cache_frame_data=False)
    try:
        plt.show()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return animation


def main(argv=None):
    """Start bundled, custom-file, or live trajectory playback."""
    if argv is None:
        argv = sys.argv[1:]

    # ``launch_ros.actions.Node`` appends ROS arguments such as
    # ``--ros-args -r __node:=trajectory_replay`` to every executable.  These
    # are meaningful to rclpy nodes, but this saved-file viewer is a normal
    # Matplotlib process.  Keep only the application arguments that appear
    # before ROS's delimiter so argparse does not mistake a remap for a mode.
    if '--ros-args' in argv:
        argv = argv[:argv.index('--ros-args')]

    parser = argparse.ArgumentParser(description='Matplotlib growing LIO 2D trajectory')
    parser.add_argument('--dataset', choices=('1', '2'), default='1',
                        help='Saved LIO dataset to replay (default: 1)')
    parser.add_argument('--speed', type=float, default=1.,
                        help='Playback speed for the selected dataset (default: 1x)')
    sub = parser.add_subparsers(dest='mode')
    p = sub.add_parser('file', help='Animate a generated trajectory.csv')
    p.add_argument('trajectory_csv')
    p.add_argument('--speed', type=float, default=argparse.SUPPRESS)
    p.add_argument('--gif', help='Save an animated GIF instead of opening a window')
    p = sub.add_parser('ros', help='Plot incoming predicted and reference Odometry')
    p.add_argument('--metadata', required=True, help='Extracted cache metadata.json for physical-origin alignment')
    p.add_argument('--predicted-topic', default='/lio_slam/odom')
    p.add_argument('--reference-topic', default='/odom')
    args = parser.parse_args(argv)
    if args.mode in (None, 'file'):
        if args.speed <= 0:
            parser.error('--speed must be positive')
        if args.mode == 'file':
            csv_file, gif = args.trajectory_csv, args.gif
        else:
            csv_file = bundled_trajectory(args.dataset)
            gif = None
        if not Path(csv_file).is_file():
            parser.error(f'Trajectory file is missing: {csv_file}')
        view_file(csv_file, args.speed, gif=gif)
    else:
        view_ros(args.predicted_topic, args.reference_topic, args.metadata)


if __name__ == '__main__':
    main()
