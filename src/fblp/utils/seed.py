"""Reproducible seeding."""

import random

import numpy as np
import torch
import torch_geometric


def seed_everything(seed: int) -> None:
    """Seed ``random``, NumPy, torch (all devices) and PyTorch Geometric.

    Args:
        seed: A non-negative integer below ``2**32``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_geometric.seed_everything(seed)
