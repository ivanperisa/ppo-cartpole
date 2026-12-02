# How we work with git

- `main` should always run. Don't push directly to it.
- make a branch per feature, e.g. `gae`, `training-loop`, `plots`
- open a pull request and get one review from someone else before merging
- small commits with clear messages ("add GAE computation", not "stuff")
- run `pytest` before opening a PR

## Code style

- comment the code properly, this is graded. Every function gets a short docstring saying what goes in and what comes out (with tensor shapes)
- keep hyperparameters in `configs/`, not hardcoded
- always set the seed through `ppo/utils.py` so runs are reproducible
- don't commit checkpoints or big log folders (`results/runs/` is in .gitignore). Final plots go in `results/plots/`
