"""Versioned configuration loading and estimator construction."""
import json
from pathlib import Path

from .estimator import LioEstimator
from .estimator_v5 import LioEstimatorV5


SUPPORTED_VERSIONS = {'locbench_v4_lio', 'locbench_v5_lio'}


def load_config(path):
    """Read a V4 or V5 configuration and reject ambiguous version labels."""
    config = json.loads(Path(path).read_text())
    version = config.get('version')
    if version not in SUPPORTED_VERSIONS:
        supported = ', '.join(sorted(SUPPORTED_VERSIONS))
        raise ValueError(
            f'Unsupported LIO version {version!r}; expected one of: {supported}')
    return config


def create_estimator(config):
    """Construct the estimator named by the versioned configuration."""
    if config['version'] == 'locbench_v5_lio':
        return LioEstimatorV5(config)
    return LioEstimator(config)
