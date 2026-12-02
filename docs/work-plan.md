# Work plan

## Timeline

The course gives us: initial plan by Friday 6pm of week 8, coding in weeks 9-15, presentation + oral exam in week 16.

| week | what | done when |
| --- | --- | --- |
| 8 | send the initial plan to the professor | email sent |
| 9 | repo setup, everyone reads the PPO paper and Spinning Up | everyone can explain the clipped objective |
| 10-11 | core implementation (networks, buffer, GAE, loss, training loop) | tests for GAE and the loss pass |
| 12 | baseline with 5 seeds, eval + plot scripts | at least 4 of 5 seeds reach 475 |
| 13-14 | ablations, all plots and the summary table | all plots from experiments.md exist |
| 15 | report, slides, cleaning up comments | full practice run of the talk |
| 16 | presentation + oral exam | |

## Who does what

Group 22: Ivan Perisa, Ana Brihac, Teodor Serafimovski. We still need to decide who takes which part.

Everyone owns one part of the code and one ablation, so everyone can explain something they actually built. Every PR gets reviewed by someone else.

| part | code | ablation | report | issue |
| --- | --- | --- | --- | --- |
| Part 1 (owner TODO) | networks, buffer, training loop | clip range | method | #18 |
| Part 2 (owner TODO) | GAE, MC returns, PPO loss, tests, truncation | GAE lambda + Monte Carlo | background | #19 |
| Part 3 (owner TODO) | configs + seeding, evaluation, plots, experiment script | epochs + rollout length | setup, results, discussion | #20 |

Shared stuff (setup, reading, baseline run, report, slides) is in #21. The weeks in the timeline above are a rough guide, not strict.

Intro, conclusion and slides we do together.

## Open questions

- page limit / template for the report? how long is the presentation?
- is the oral exam per person or per group?
