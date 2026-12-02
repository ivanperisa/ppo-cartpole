"""Evaluate a trained policy with greedy actions.

usage: python evaluate.py --checkpoint results/runs/base_seed0/model.pt --episodes 100
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    # TODO: load actor, run episodes, print mean/std return and whether it reaches 475
    raise NotImplementedError


if __name__ == "__main__":
    main()
