# PPO on CartPole

Our group project for Introduction to Deep Learning (192.151, TU Wien, WS 2026). We picked project 22: implement PPO ourselves in PyTorch and train it on CartPole-v1 from Gymnasium.

## What we want to do

- write PPO from scratch (actor + critic, GAE, clipped loss, value loss, entropy bonus, minibatch updates over several epochs)
- get it to solve CartPole. Max return is 500 (episodes get cut off at 500 steps). We count a run as successful if the trained policy averages at least 475 over 100 episodes, that's our own threshold
- run the final baseline with 10 seeds and report mean and std
- if there's time after the baseline is done, try a few ablations (5 seeds each): clip range eps (0.1 / 0.2 / 0.3), GAE lambda (0.9 / 0.95 / 0.97 and 1.0) plus a comparison with plain Monte Carlo returns, and number of epochs / rollout length

## Folder structure

```
ppo/
  networks.py     actor and critic networks
  buffer.py       stores one rollout
  gae.py          GAE + Monte Carlo returns
  ppo.py          the PPO loss and update step
  utils.py        seeding, config loading, logging
train.py          training script
evaluate.py       evaluates a saved model
plot.py           learning curves and ablation plots
run_experiments.sh  runs all configs with all seeds
configs/          yaml configs (base + one per ablation)
tests/            tests for GAE and the loss
docs/             our notes (theory, experiments, work plan)
results/          logs and plots
report/           report
presentation/     slides
```

## Setup

You need Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bash
# train the baseline with seed 0
python train.py --config configs/base.yaml --seed 0

# evaluate a trained model (100 episodes, greedy actions)
python evaluate.py --checkpoint results/runs/base_seed0/model.pt --episodes 100

# run all experiments (base.yaml with seeds 0-9, every ablation config with seeds 0-4)
bash run_experiments.sh

# make the plots
python plot.py --runs results/runs --out results/plots

# tests
pytest
```

## Docs

- [docs/theory.md](docs/theory.md) - our notes on policy gradients, GAE and PPO
- [docs/experiments.md](docs/experiments.md) - hyperparameters, ablations, what we measure
- [docs/work-plan.md](docs/work-plan.md) - timeline, who does what, report split
- [docs/contributing.md](docs/contributing.md) - how we use git

## References

- Schulman et al. 2017, Proximal Policy Optimization Algorithms, https://arxiv.org/abs/1707.06347
- Schulman et al. 2015, High-Dimensional Continuous Control Using Generalized Advantage Estimation, https://arxiv.org/abs/1506.02438
- Sutton & Barto 2018, Reinforcement Learning: An Introduction (2nd ed.), http://incompleteideas.net/book/the-book-2nd.html
- Gymnasium CartPole: https://gymnasium.farama.org/environments/classic_control/cart_pole/ (the brief links the old gymlibrary.dev docs, Gymnasium is the maintained version)
- Spinning Up PPO: https://spinningup.openai.com/en/latest/algorithms/ppo.html
- Stable-Baselines3 (https://github.com/DLR-RM/stable-baselines3) and CleanRL (https://github.com/vwxyzjn/cleanrl), we only use these to compare our results, not to copy code
