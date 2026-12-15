"""Resolve package resources in both source and installed ROS environments."""

from pathlib import Path


def package_share() -> Path:
    """Return the directory containing launch, config, and trajectory data.

    A normal ``ros2 run`` or ``ros2 launch`` invocation reads resources from the
    ament share directory.  The source-tree fallback is useful for developers
    running a module directly before building the workspace.
    """
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory('lio_slam'))
    except (ImportError, LookupError):
        return Path(__file__).resolve().parents[1]


def default_config() -> Path:
    """Return the packaged estimator configuration."""
    return package_share() / 'config' / 'default.json'


def bundled_trajectory(dataset: str) -> Path:
    """Return a bundled trajectory CSV for dataset ``1`` or ``2``."""
    return package_share() / 'trajectories' / f'dataset_{dataset}' / 'trajectory.csv'
