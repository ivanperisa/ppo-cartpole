#!/usr/bin/env bash
# runs every config in configs/ with seeds 0-4
set -e
for cfg in configs/*.yaml; do
  for seed in 0 1 2 3 4; do
    echo "running $cfg seed $seed"
    python train.py --config "$cfg" --seed "$seed"
  done
done
