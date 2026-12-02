"""Train PPO on CartPole.

usage: python train.py --config configs/base.yaml --seed 0
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/runs")
    args = parser.parse_args()
    # TODO: make envs, networks, optimizer, then loop: rollout -> GAE -> update -> log
    raise NotImplementedError


if __name__ == "__main__":
    main()
