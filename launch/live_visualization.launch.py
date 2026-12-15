"""Launch live LIO and its two-trajectory viewer together."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Describe the estimator plus the live predicted/reference plot."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'metadata',
            description='Absolute path to extracted cache metadata.json.',
        ),
        DeclareLaunchArgument('predicted_topic', default_value='/lio_slam/odom'),
        DeclareLaunchArgument('reference_topic', default_value='/odom'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        Node(
            package='lio_slam',
            executable='lio_slam_node',
            name='lio_slam',
            output='screen',
            parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}],
        ),
        Node(
            package='lio_slam',
            executable='trajectory_viewer',
            name='live_trajectory_viewer',
            output='screen',
            arguments=[
                'ros',
                '--metadata', LaunchConfiguration('metadata'),
                '--predicted-topic', LaunchConfiguration('predicted_topic'),
                '--reference-topic', LaunchConfiguration('reference_topic'),
            ],
        ),
    ])
