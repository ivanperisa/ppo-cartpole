# Work plan

## Timeline

The course gives us: initial plan by Friday 6pm of week 8, coding in weeks 9-15, presentation + oral exam in week 16.

| week | phase | done when |
| --- | --- | --- |
| 8 | send the initial plan to the professor | email sent |
| 9 | Phase 0: repo setup, everyone reads the PPO paper and Spinning Up, agree on interfaces, pick owners | everyone can explain the clipped objective, interfaces agreed |
| 10-11 | Phase 1: everyone builds their part in parallel | GAE and loss tests pass, update loop runs on a fake buffer, `plot.py` works on fake CSVs (M1) |
| 12 | Phase 2: write `train.py` together and debug | one seed reaches an average of 475+ within 500k env steps (M2) |
| 13 | Phase 3: freeze the code, final baseline with 10 seeds, eval + plots | plot and mean ± std table exist (M3) |
| 14-15 | Phase 4: report, slides, cleaning up comments. Bonus ablations only if M3 is done | full practice run of the talk (M4) |
| 16 | presentation + oral exam | |

The weeks are a rough guide, not strict. The Christmas break falls in Phase 1 on purpose: everyone's Phase 1 tasks are independent, so each of us can work at our own pace. We do one check-in call around 4 January.

## Who does what

Group 22: Teodor Serafimovski (A), Ana Brihac (B), Ivan Perisa (C).

Everyone owns one part of PPO plus one part of the infrastructure, so everyone can explain something they actually built. `train.py` we write together.

| person | profile | PPO part | infrastructure | issues |
| --- | --- | --- | --- | --- |
| A, policy side: Teodor (@TeodorS27) | theory-minded, likes the math | actor, action sampling, clipped loss, entropy bonus | evaluation, model save/load | #18: #3, #6, #24 |
| B, data side: Ana (@ana-brihac) | careful, methodical | rollout collection, terminated vs truncated, GAE + MC returns | config loading, seeding, multi-seed runs | #19: #23, #5, #9 |
| C, critic and optimization: Ivan (@ivanperisa) | practical, likes PyTorch training and debugging | critic, value loss, update loop, health metrics (approx KL, clip fraction, explained variance) | plots, leads the final runs | #20: #22, #6, #7, #10 |
| all | | `train.py` (#25) | | #21 |

So nobody only knows their own part:

- teach-back: when a part works, its owner explains it to the other two (about 15 min)
- rotating code review: Teodor reviews Ana's PRs, Ana reviews Ivan's, Ivan reviews Teodor's
- debugging in Phase 2 we do together

## Report and presentation

| section | owner |
| --- | --- |
| introduction | whoever finishes their section first |
| background (MDP, policy gradients, PPO objective) | A |
| environment (CartPole, termination vs truncation) | B |
| advantages (GAE, role of lambda) | B |
| networks and loss | A (policy, entropy) + C (value loss) |
| training procedure and hyperparameters | C |
| experimental setup | B (seeding) + C (metrics) |
| results and stability | C |
| discussion and conclusion | all |

The presentation follows the same order: A explains PPO, B the data and advantages, C the training and results.

## Bonus ablations

Only after the final baseline is done (M3), see #26. Everyone runs the ablation for the part they built: A clip range, B GAE lambda + Monte Carlo, C epochs and rollout length.

## Open questions

- page limit / template for the report? how long is the presentation?
- is the oral exam per person or per group?
