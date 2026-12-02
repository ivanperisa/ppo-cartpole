"""Make learning curves (mean +- std over seeds) and ablation plots from the CSV logs.

usage: python plot.py --runs results/runs --out results/plots
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--out", default="results/plots")
    args = parser.parse_args()
    # TODO
    raise NotImplementedError


if __name__ == "__main__":
    main()
