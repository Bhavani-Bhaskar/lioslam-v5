"""Independent MCAP extraction for LIO; reference is saved in a separate file."""
import json
from pathlib import Path
import numpy as np

# topic using for localization
LIDAR = '/point_cloud_raw'
IMU = '/zed2i/zed_node/imu/data_raw'
REFERENCE = '/odom'

def stamp(message):
    """Convert a ROS header timestamp to floating-point seconds."""
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def extract(bag, output, lidar_topic=LIDAR, imu_topic=IMU, reference_topic=REFERENCE):
    """Read an MCAP ROS 2 bag. Requires a sourced ROS 2 Jazzy environment."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu, PointCloud2
    from nav_msgs.msg import Odometry
    from tf2_msgs.msg import TFMessage
    from sensor_msgs_py import point_cloud2
    from scipy.spatial.transform import Rotation
    from .geometry import pose

    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Cache already exists: {output}')
    output.mkdir(parents=True)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[lidar_topic, imu_topic, reference_topic, '/tf_static']))
    imu, scans, events, refs = [], [], [], []
    mounting = {}
    frames = {}
    count = 0
    with (output / 'points.bin').open('wb') as stream:
        while reader.has_next():
            topic, raw, received = reader.read_next()
            arrival = received * 1e-9
            if topic == lidar_topic:
                msg = deserialize_message(raw, PointCloud2)
                fields = [f.name for f in msg.fields]
                if 'time' not in fields:
                    raise ValueError('LiDAR PointCloud2 has no per-point time field')
                cloud = point_cloud2.read_points(msg, field_names=['x', 'y', 'z', 'time'], skip_nans=False)
                a = np.column_stack([cloud[name].reshape(-1) for name in ['x', 'y', 'z', 'time']]).astype('<f4')
                stream.write(a.tobytes())
                scans.append([stamp(msg), arrival, count, len(a)])
                events.append([arrival, 1, len(scans) - 1])
                count += len(a)
                frames['lidar'] = msg.header.frame_id
                if len(scans) % 1000 == 0:
                    print('extracted scans', len(scans), flush=True)
            elif topic == imu_topic:
                msg = deserialize_message(raw, Imu)
                g, a = msg.angular_velocity, msg.linear_acceleration
                imu.append([stamp(msg), arrival, g.x, g.y, g.z, a.x, a.y, a.z])
                events.append([arrival, 0, len(imu) - 1])
                frames['imu'] = msg.header.frame_id
            elif topic == reference_topic:
                msg = deserialize_message(raw, Odometry)
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                refs.append([stamp(msg), arrival, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                frames['reference'] = [msg.header.frame_id, msg.child_frame_id]
            else:
                for edge in deserialize_message(raw, TFMessage).transforms:
                    pair = (edge.header.frame_id, edge.child_frame_id)
                    if pair in [('base_link', 'laser_link'), ('base_footprint', 'base_link')]:
                        p, q = edge.transform.translation, edge.transform.rotation
                        key = 'base_lidar' if pair[1] == 'laser_link' else 'footprint_base'
                        mounting[key] = pose(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                                             [p.x, p.y, p.z]).tolist()
    if not scans or not imu or not refs:
        raise ValueError('Bag must contain LiDAR, IMU, and reference odometry for a full report')
    np.savez(output / 'sensors.npz', imu=np.array(imu), scans=np.array(scans), events=np.array(events))
    np.savez(output / 'references.npz', odom=np.array(refs))
    offsets = {name: float(np.median(np.array(rows)[:20, 1] - np.array(rows)[:20, 0]))
               for name, rows in [('imu', imu), ('lidar', scans)]}
    meta = dict(source=str(Path(bag).resolve()), frames=frames, mounting=mounting,
                clock_offsets_s=offsets,
                clock_policy='median of first 20 receipt-minus-header samples; constant transport-delay assumption',
                point_time_policy='relative seconds; deskew disabled pending driver timing validation',
                imu_extrinsic='rotation fitted online from observable angular increments; translation unavailable',
                topics=dict(lidar=lidar_topic, imu=imu_topic, reference=reference_topic))
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2))
    print('extraction complete', output, flush=True)
