"""Advantage estimation: GAE and plain Monte Carlo returns.

Formulas are in docs/theory.md (GAE paper eq. 16, PPO paper eq. 11-12).
"""
import torch


def compute_gae(rewards, values, dones, next_value, next_done, gamma, lam):
    """Compute GAE advantages and returns.

    rewards, values, dones: (T, N)
    next_value, next_done: (N,), value and done flag for the state after the last step
    returns: advantages (T, N), returns (T, N) where returns = advantages + values
    """
    # TODO: loop backwards over t
    raise NotImplementedError


def compute_mc_returns(rewards, values, dones, next_value, next_done, gamma):
    """Monte Carlo style returns (same as GAE with lambda = 1). Same shapes as compute_gae."""
    # TODO
    raise NotImplementedError
