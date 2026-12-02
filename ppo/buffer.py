"""Rollout buffer: stores T steps from N envs for one PPO update."""
import torch


class RolloutBuffer:
    """Holds obs, actions, log probs, rewards, dones and values, each of shape (T, N, ...)."""

    def __init__(self, num_steps, num_envs, obs_dim, device="cpu"):
        # TODO: allocate the tensors
        raise NotImplementedError

    def add(self, step, obs, action, log_prob, reward, done, value):
        """Store one step for all envs at index `step`."""
        # TODO
        raise NotImplementedError

    def flatten(self):
        """Return everything reshaped to (T*N, ...) for the minibatch updates."""
        # TODO
        raise NotImplementedError
