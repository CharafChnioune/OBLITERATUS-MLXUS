"""Reproducibility utilities for deterministic abliteration runs.

Sets all random seeds (Python, NumPy, MLX) for reproducibility.

Usage:
    from obliteratus.reproducibility import set_seed

    set_seed(42)  # sets all seeds
    set_seed(42, deterministic=False)  # seeds only, faster
"""

from __future__ import annotations

import logging
import os
import random

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set all random seeds for reproducibility.

    Args:
        seed: The seed value to use everywhere.
        deterministic: If True, request deterministic behavior where possible.
            Note: MLX does not have a global deterministic mode like PyTorch,
            but we set the seed for its random number generator.
    """
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import mlx.core as mx
        mx.random.seed(seed)
    except ImportError:
        pass

    logger.debug("Seeds set to %d (deterministic=%s)", seed, deterministic)
