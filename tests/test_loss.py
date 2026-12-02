"""Tests for the PPO loss.

Ideas: if new == old log probs the ratio is 1 and clipping does nothing.
If the ratio is way above 1 + eps with a positive advantage, the policy
loss should not depend on the ratio anymore (gradient 0).
"""
import pytest


@pytest.mark.skip(reason="TODO")
def test_ratio_one_no_clipping():
    pass


@pytest.mark.skip(reason="TODO")
def test_clipping_positive_advantage():
    pass
