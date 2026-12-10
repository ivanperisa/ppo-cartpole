#!/usr/bin/env bash
# runs the baseline (configs/base.yaml) with seeds 0-9
# and every ablation config in configs/ with seeds 0-4
set -e
for seed in 0 1 2 3 4 5 6 7 8 9; do
  echo "running configs/base.yaml seed $seed"
  python train.py --config configs/base.yaml --seed "$seed"
done
for cfg in configs/*.yaml; do
  [ "$cfg" = "configs/base.yaml" ] && continue
  for seed in 0 1 2 3 4; do
    echo "running $cfg seed $seed"
    python train.py --config "$cfg" --seed "$seed"
  done
done
