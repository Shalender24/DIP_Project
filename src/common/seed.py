"""Reproducibility utilities for setting random seeds across libraries."""

import os
import random


def set_seed(seed: int = 0) -> None:
    """Set random seed across Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer seed value.

    Note:
        Some PyTorch scatter/gather operations and CUDA atomic operations
        may remain nondeterministic across certain GPU architectures.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
