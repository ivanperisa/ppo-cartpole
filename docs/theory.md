# Theory notes

Our notes on the stuff we need for the project. Everyone should understand all of this for the presentation and the oral exam, not just the part they coded.

## RL setup

At every step the agent is in a state s_t, picks an action a_t from its policy pi(a|s), gets a reward r_t and ends up in s_{t+1}. An episode ends when it terminates (pole falls / cart leaves the screen) or gets truncated (CartPole-v1 stops after 500 steps).

We want to maximize the discounted return

$$G_t = \sum_{k \ge 0} \gamma^k r_{t+k}$$

with gamma = 0.99 or so.

For CartPole the state is 4 numbers (cart position, cart velocity, pole angle, pole angular velocity), there are 2 actions (0 = push left, 1 = push right) and you get +1 reward for every step, including the last one. The episode terminates when the pole angle goes past ±12° or the cart goes past ±2.4, and gets truncated after 500 steps. So max return is 500. (all from the Gymnasium CartPole page)

Reading: Sutton & Barto book (chapter on finite MDPs), Gymnasium CartPole page

## Policy gradient

The policy is a network with parameters theta. The idea is to make actions that turned out well more likely. From the policy gradient theorem:

$$\nabla_\theta J(\theta) = \mathbb{E}\left[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\right]$$

So we push up the log prob of an action depending on its advantage A_t (how much better than expected it was). You could also just use the return G_t here (that's REINFORCE) but the variance is really high.

Reading: Sutton & Barto (policy gradient chapter), Spinning Up "Part 3: Intro to Policy Optimization"

## Advantage and critic

V(s) = expected return from state s with the current policy. The advantage is

$$A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$$

so it's positive if the action was better than what the policy usually gets in that state. We learn V with a second network (the critic) by regressing on the returns we observe. Subtracting V as a baseline doesn't change the expected gradient but reduces variance a lot.

## GAE

TD error:

$$\delta_t = r_t + \gamma V(s_{t+1})(1 - d_{t+1}) - V(s_t)$$

where d = 1 if the episode terminated (then there's no future value). GAE is a weighted sum of these:

$$\hat{A}_t = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l}$$

This is eq. (16) in the GAE paper (and eq. (11)-(12) in the PPO paper, where it's cut off at the end of the rollout). You compute it backwards over the rollout:

$$\hat{A}_t = \delta_t + \gamma\lambda (1 - d_{t+1}) \hat{A}_{t+1}$$

- lambda = 0: just the one step TD error (GAE paper eq. 17), low variance but biased if V is bad
- lambda = 1: Monte Carlo advantage G_t - V(s_t) (eq. 18), no bias but high variance

The paper says lambda in between is a compromise between bias and variance.

Value target for the critic: R_t = A_t + V(s_t)

Note on truncation: if an episode gets cut off at 500 steps the agent didn't actually fail, so we should still bootstrap from V(s_{t+1}). Gymnasium gives terminated and truncated separately so we can handle it. Interesting: CleanRL just treats truncated like terminated, and the 37 implementation details blog says they kept it that way on purpose to reproduce the original code, even though bootstrapping would be more correct. We should decide what we do and mention it in the report.

Reading: GAE paper (Schulman et al. 2015), sections 3-4

## Clipped objective

After collecting a rollout with the old policy we do several gradient steps on the same data. To not move too far away from the old policy, PPO uses the ratio

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$$

and the clipped objective (PPO paper, eq. 7)

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\,\hat{A}_t\right)\right]$$

Because of the min, there's nothing to gain from pushing the ratio past 1 +- eps, so the policy doesn't change too much in one update. The paper tried eps = 0.1, 0.2 and 0.3 and 0.2 worked best (Table 1), so that's our baseline.

In code: ratio = exp(new_log_prob - old_log_prob), that's more stable than dividing.

## Full loss

The paper (eq. 9) writes an objective L^CLIP - c1 L^VF + c2 S that gets maximized. We minimize the negative of it, which is the same thing:

$$L = -L^{\text{CLIP}} + c_1 \, \mathbb{E}_t\left[(V(s_t) - R_t)^2\right] - c_2 \, \mathbb{E}_t\left[H(\pi(\cdot \mid s_t))\right]$$

- value loss with c1 trains the critic (CleanRL uses 0.5, the paper used 1 for Atari)
- entropy bonus with c2 (0.01 in the paper's Atari runs and in CleanRL) keeps the policy from getting deterministic too early, so it keeps exploring

## Training loop (pseudocode)

```
for each iteration:
    collect T steps from each of the N envs with the current policy
    save obs, actions, log probs, rewards, dones, values
    compute advantages and returns with GAE
    (advantages get normalized per minibatch, like in the 37 details blog)
    for epoch in 1..K:
        shuffle the N*T samples into minibatches
        for each minibatch:
            normalize advantages in the minibatch
            compute loss, Adam step (with grad norm clipping, e.g. 0.5)
```

Things worth logging: approx KL between old and new policy, clip fraction (how often clipping kicks in), entropy, policy loss and value loss.

## Implementation details that matter

From "The 37 Implementation Details of Proximal Policy Optimization" (Huang et al., ICLR Blog Track 2022, https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/):

- vectorized envs
- orthogonal init: sqrt(2) for hidden layers, 0.01 for the actor output layer, 1 for the critic output layer
- learning rate linearly decayed to 0
- advantage normalization per minibatch
- global gradient norm clipping at 0.5
- separate actor and critic MLPs, 2 hidden layers of 64 with tanh

We should say in the report which of these we used.
