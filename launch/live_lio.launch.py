"""Launch the live LIO estimator with configurable simulation time."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    """Describe the live estimator node."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            choices=['true', 'false'],
            description='Use /clock, normally true while replaying a ROS bag.',
        ),
        DeclareLaunchArgument(
            'config',
            default_value=PathJoinSubstitution([
                FindPackageShare('lio_slam'), 'config', 'default.json']),
            description='Versioned LIO configuration JSON (V4 or V5).',
        ),
        Node(
            package='lio_slam',
            executable='lio_slam_node',
            name='lio_slam',
            output='screen',
            arguments=['--config', LaunchConfiguration('config')],
            parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}],
        ),
    ])
