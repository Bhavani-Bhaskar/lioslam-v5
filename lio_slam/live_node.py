"""ROS 2 adapter for live LiDAR-IMU odometry.

The node deliberately subscribes only to LiDAR and IMU.  Reference odometry is
never passed to the estimator; it is used only by the optional viewer.
"""
import argparse

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py import point_cloud2
from scipy.spatial.transform import Rotation

from .data import stamp
from .paths import default_config
from .versions import create_estimator, load_config


class LioNode(Node):
    """Connect the configured V4 or V5 estimator to ROS messages."""

    def __init__(self, config):
        super().__init__('lio_slam')
        self.config = config
        self.engine = create_estimator(config)
        self.offsets = []
        self.offset = None
        self.state = None
        self.child_frame = 'laser_link'
        self.create_subscription(
            Imu, config['imu_topic'], self.imu, qos_profile_sensor_data
        )
        self.create_subscription(
            PointCloud2,
            config['lidar_topic'],
            self.scan,
            qos_profile_sensor_data,
        )
        self.pub = self.create_publisher(Odometry, config['predicted_topic'], 10)
        self.create_timer(1 / config['output_hz'], self.publish)

    def imu(self, msg):
        """Feed one IMU sample to the estimator after clock alignment."""
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < 1e6:  # Simulated /clock has not started yet.
            return
        if self.offset is None:
            self.offsets.append(now - stamp(msg))
            if len(self.offsets) >= 20:
                self.offset = float(np.median(self.offsets))
            return
        g, a = msg.angular_velocity, msg.linear_acceleration
        self.engine.add_imu(stamp(msg) + self.offset, [g.x, g.y, g.z], [a.x, a.y, a.z])

    def scan(self, msg):
        """Convert a PointCloud2 message and process one LiDAR scan."""
        fields = ['x', 'y', 'z'] + (['time'] if 'time' in [f.name for f in msg.fields] else [])
        cloud = point_cloud2.read_points(msg, field_names=fields, skip_nans=False)
        arr = np.column_stack([cloud[name].reshape(-1) for name in fields])
        point_times = arr[:, 3] if len(fields) == 4 else None
        result = self.engine.process(stamp(msg), arr[:, :3], point_times)
        if result is not None:
            self.state = result
            self.child_frame = msg.header.frame_id

    def publish(self):
        """Publish a short-horizon prediction from the newest accepted state."""
        if self.state is None:
            return
        now = self.get_clock().now()
        dt = now.nanoseconds * 1e-9 - self.state['stamp']
        if not 0 <= dt <= self.config['maximum_state_age_s']:
            return
        measurement_age = now.nanoseconds * 1e-9 - self.state['measurement_stamp']
        if measurement_age > self.config['maximum_state_age_s']:
            return
        state = self.state
        pose = state['pose'].copy()
        pose[:3, 3] += state['velocity'] * dt
        pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(state['omega'] * dt).as_matrix()
        msg = Odometry()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'lio_slam_origin'
        msg.child_frame_id = self.child_frame
        p = msg.pose.pose.position
        p.x, p.y, p.z = map(float, pose[:3, 3])
        q = msg.pose.pose.orientation
        q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(pose[:3, :3]).as_quat())
        v = msg.twist.twist.linear
        v.x, v.y, v.z = map(float, pose[:3, :3].T @ state['velocity'])
        w = msg.twist.twist.angular
        w.x, w.y, w.z = map(float, state['omega'])
        # Covariance is unknown. ROS zero-filled fields do not mean zero uncertainty.
        self.pub.publish(msg)


def main():
    """Run the ROS node while preserving ROS-specific command-line arguments."""
    p = argparse.ArgumentParser(description='Live LocBench V4/V5 LIO ROS 2 node')
    p.add_argument('--config', default=str(default_config()))
    args, ros_args = p.parse_known_args()
    config = load_config(args.config)
    rclpy.init(args=ros_args)
    node = LioNode(config)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
