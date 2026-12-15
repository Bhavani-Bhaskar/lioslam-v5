"""Launch the saved trajectory viewer with dataset and speed arguments."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Describe an adjustable-speed replay of a bundled trajectory."""
    dataset = LaunchConfiguration('dataset')
    speed = LaunchConfiguration('speed')

    return LaunchDescription([
        DeclareLaunchArgument(
            'dataset',
            default_value='1',
            choices=['1', '2'],
            description='Bundled trajectory dataset to replay.',
        ),
        DeclareLaunchArgument(
            'speed',
            default_value='1.0',
            description='Positive playback multiplier, for example 1, 2, or 5.',
        ),
        Node(
            package='lio_slam',
            executable='trajectory_viewer',
            name='trajectory_replay',
            output='screen',
            arguments=['--dataset', dataset, '--speed', speed],
        ),
    ])
