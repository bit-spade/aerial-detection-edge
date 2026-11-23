"""Random seed utilities for experiment reproducibility.

Why this module exists:
Guarantees consistent weight initialization, data shuffling, and augmentation seeds
across Python random, NumPy, and PyTorch (CPU and CUDA/MPS).
"""

import os
import random

import numpy as np
import torch


def fix_random_seeds(seed: int = 42) -> None:
    """Fix random seeds across all standard ML libraries and backends."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
