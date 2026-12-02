"""Actor and critic networks.

Both are small MLPs (2 hidden layers of 64, tanh), see docs/theory.md.
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer, std=2 ** 0.5, bias_const=0.0):
    """Orthogonal init for the weights, constant bias. Returns the layer."""
    # TODO
    raise NotImplementedError


class Actor(nn.Module):
    """Maps an observation to a categorical distribution over actions.

    obs (batch, obs_dim) -> Categorical with logits (batch, n_actions)
    """

    def __init__(self, obs_dim, n_actions, hidden_size=64):
        super().__init__()
        # TODO: build the MLP, last layer with std=0.01
        raise NotImplementedError

    def forward(self, obs):
        # TODO
        raise NotImplementedError


class Critic(nn.Module):
    """Maps an observation to the state value V(s).

    obs (batch, obs_dim) -> value (batch,)
    """

    def __init__(self, obs_dim, hidden_size=64):
        super().__init__()
        # TODO: build the MLP, last layer with std=1.0
        raise NotImplementedError

    def forward(self, obs):
        # TODO
        raise NotImplementedError
