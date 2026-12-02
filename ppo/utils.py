"""Small helpers: seeding, config loading, CSV logging."""
import random

import numpy as np
import torch
import yaml


def set_seed(seed):
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path):
    """Load a yaml config. If it has a `base:` key, load that file first and override it."""
    # TODO
    raise NotImplementedError
