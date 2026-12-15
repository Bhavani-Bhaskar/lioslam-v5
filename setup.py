"""Packaging configuration for the lio_slam ROS 2 Python package."""

from glob import glob
from pathlib import Path

from setuptools import find_packages, setup

package_name = 'lio_slam'

setup(
    name=package_name,
    version='5.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.json')),
        ('share/' + package_name + '/docs', glob('docs/*')),
        ('share/' + package_name + '/trajectories/dataset_1',
         [str(path) for path in Path('trajectories/dataset_1').glob('*')]),
        ('share/' + package_name + '/trajectories/dataset_2',
         [str(path) for path in Path('trajectories/dataset_2').glob('*')]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bhaskar',
    maintainer_email='gandhambhaskar975@gmail.com',
    description='Readable ROS 2 package for LocBench V4 and V5 LiDAR-IMU odometry.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'lio_slam_node = lio_slam.live_node:main',
            'lio_slam_pipeline = lio_slam.pipeline:main',
            'trajectory_viewer = lio_slam.view_trajectory:main',
        ],
    },
)
