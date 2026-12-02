"""Tests for ppo/gae.py.

Idea: take a tiny rollout (like T=3, N=1), compute the advantages by hand
on paper and check the code gives the same numbers. Also check that
lambda = 1 gives the same as compute_mc_returns.
"""
import pytest


@pytest.mark.skip(reason="TODO")
def test_gae_small_example():
    pass


@pytest.mark.skip(reason="TODO")
def test_gae_lambda_one_equals_mc():
    pass
