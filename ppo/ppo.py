"""PPO loss and update step (see docs/theory.md, PPO paper eq. 7 and 9)."""
import torch


def ppo_loss(new_log_probs, old_log_probs, advantages, new_values, returns, entropy,
             clip_eps, vf_coef, ent_coef):
    """Total loss = -L_clip + c1 * value loss - c2 * entropy.

    All inputs are 1D tensors of the minibatch size.
    Returns the total loss and a dict with the parts (policy loss, value loss,
    entropy, approx KL, clip fraction) for logging.
    """
    # TODO
    raise NotImplementedError


def update(actor, critic, optimizer, batch, cfg):
    """Run K epochs of minibatch updates on one flattened rollout. Returns averaged stats."""
    # TODO
    raise NotImplementedError
