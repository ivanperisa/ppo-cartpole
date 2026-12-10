# Experiments

## Baseline hyperparameters

We start from the CleanRL CartPole defaults (cleanrl/ppo.py) since they're known to work, and only change one thing at a time for the ablations.

| hyperparameter | value |
| --- | --- |
| parallel envs N | 4 |
| rollout length T (steps per env) | 128 |
| total env steps | 500,000 |
| gamma | 0.99 |
| GAE lambda | 0.95 |
| clip eps | 0.2 |
| epochs K per rollout | 4 |
| minibatches per epoch | 4 |
| learning rate (Adam, eps 1e-5) | 2.5e-4, linearly decayed to 0 |
| value coef c1 | 0.5 |
| entropy coef c2 | 0.01 |
| max grad norm | 0.5 |
| network | separate actor and critic, 2 hidden layers of 64, tanh |

Note: CleanRL also clips the value loss by default. We leave that out at first (it's not in the brief) and maybe try it later.

## Baseline

The final baseline gets 10 seeds (0 to 9). We freeze and tag the code before these runs; any later fix means rerunning them.

## Ablations (bonus)

We only run these after the final baseline results are done (see #26). Every setting gets 5 seeds (0 to 4).

| experiment | values | runs |
| --- | --- | --- |
| clip range | eps = 0.1, 0.3 | 10 |
| GAE lambda | lambda = 0.9, 0.97, 1.0 | 15 |
| GAE vs Monte Carlo | plain MC returns (use_gae: false) | 5 |
| epochs per rollout | K = 1, 10, 20 | 15 |
| rollout length | T = 32, 512 | 10 |

10 baseline runs plus 55 ablation runs, 65 in total. CartPole is small so this should run fine on our laptops. Each of us runs the ablation for the part we built: A clip range, B GAE lambda + Monte Carlo, C epochs and rollout length.

For the epochs and rollout length ablations the brief wants us to discuss sample efficiency vs overfitting: more epochs per rollout squeeze more out of each batch of data, but too many and the policy overfits to that one rollout (we should see it in approx KL and clip fraction going up). Same tradeoff the other way for rollout length.

## What we measure

- final return: mean return of the trained policy over 100 episodes with greedy actions
- success rate: fraction of seeds that reach our threshold of 475 (max possible is 500)
- sample efficiency: env steps until the average training return over the last 100 episodes first gets above 475
- stability: std over seeds, and whether it collapses again after solving

Everything reported as mean ± std over the seeds (10 for the baseline, 5 for each ablation setting).

## Plots

1. baseline learning curve (return vs env steps, mean line + std band)
2. one plot per ablation, same axes, one line per setting
3. table with final return, success rate and steps to solve for every config
4. training diagnostics: approx KL, clip fraction, entropy, value loss
