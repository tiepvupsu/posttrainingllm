---
layout: "section"
lang: "en"
title: "The policy gradient for a trajectory"
slug: "pg-derive"
permalink: "/pg-derive"
---

[REINFORCE](policy-gradient#reinforce) handled one action and one reward. Here the policy takes many actions, rewards arrive along the way, and the environment has its own randomness. We derive the gradient of the expected return in this setting.

## The goal

A policy $$\pit(a\given s)$$ with parameters $$\theta$$ acts in an [MDP](mdp) for $$T$$ steps and produces a trajectory $$\tau=(s_0,a_0,r_0,s_1,\dots,s_T)$$ with [return](return) $$R(\tau)$$. We want to maximize

$$
J(\pit)=\E_{\tau\sim\pit}[R(\tau)]
$$

by gradient ascent, $$\theta\gets\theta+\eta\,\grad J(\pit)$$ with step size $$\eta$$. The gradient $$\grad J(\pit)$$ is the *policy gradient*. Nothing below depends on whether the return is discounted, $$R(\tau)=\sum_t\gamma^tr_t$$, or not.

## Five facts

1.  **Probability of a trajectory.** The start state, each action and each transition are drawn in turn ([the MDP](mdp#eq:traj)):

    $$
    P(\tau\given\theta)=\rho_0(s_0)\prod_{t=0}^{T-1}P(s_{t+1}\given s_t,a_t)\,\pit(a_t\given s_t).
    $$

2.  **Log-derivative trick** ([the lemma](policy-gradient#lem:score)). Since $$\grad\log P=\grad P/P$$,

    $$
    \grad P(\tau\given\theta)=P(\tau\given\theta)\,\grad\log P(\tau\given\theta).
    $$

3.  **Log-probability of a trajectory.** The log turns the product into a sum:

    $$
    \log P(\tau\given\theta)=\log\rho_0(s_0)+\sum_{t=0}^{T-1}\big(\log P(s_{t+1}\given s_t,a_t)+\log\pit(a_t\given s_t)\big).
    $$

4.  **The environment does not depend on $$\theta$$.** $$\rho_0$$, $$P$$ and $$R(\tau)$$ are fixed by the world, so their gradients are zero.

5.  **Grad-log-prob of a trajectory.** By facts 3 and 4, only the policy terms survive:

    $$
    \grad\log P(\tau\given\theta)=\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t).
    $$

## The theorem

<div class="theorem theorem-theorem" id="thm:pg" markdown="1">

**Theorem (Basic policy gradient)**

For an MDP with bounded horizon and rewards and a differentiable policy,

$$
\grad J(\pit)=\E_{\tau\sim\pit}\Big[\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t)\,R(\tau)\Big]. \label{eq:pg-basic}
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the basic policy gradient**

1. **Write the expectation as a sum over trajectories.** $$\grad J=\grad\sum_\tau P(\tau\given\theta)R(\tau)$$. (For continuous states read the sum as an integral.)
2. **Move the gradient inside.** $$\grad J=\sum_\tau\grad P(\tau\given\theta)\,R(\tau)$$. $$R(\tau)$$ has no $$\theta$$ in it (fact 4). Bounded rewards and horizon make the swap legal.
3. **Apply the log-derivative trick (fact 2).** $$\grad J=\sum_\tau P(\tau\given\theta)\,\grad\log P(\tau\given\theta)\,R(\tau)=\E_{\tau\sim\pit}\big[\grad\log P(\tau\given\theta)\,R(\tau)\big]$$.
4. **Replace the trajectory score (fact 5).** $$\grad\log P(\tau\given\theta)=\sum_t\grad\log\pit(a_t\given s_t)$$, which gives [](#eq:pg-basic).

</div>

The dynamics dropped out. We never need $$P(s'\given s,a)$$ or its derivative, only the ability to sample from it. This is what *model-free* means, and it is why the same estimator works for a physics simulator, a code sandbox or a reward model. The Markov property was not used either: if transitions depended on the whole history, those factors would still be free of $$\theta$$ and still drop out.

For one action ($$T=1$$) the theorem is [REINFORCE](policy-gradient#eq:pg) again.

## A check where everything is computable

<div class="example" markdown="1">

**Example: one step, two actions**

Logits $$(\theta,0)$$, so $$\pit(1)=\sigma(\theta)$$ and $$\pit(2)=1-\sigma(\theta)$$, with $$\sigma$$ the sigmoid. Action 1 earns $$R=1$$, action 2 earns $$0$$.

**Exact gradient.** $$J(\theta)=\sigma(\theta)$$, so $$\grad J=\sigma(\theta)(1-\sigma(\theta))$$.

**The estimator.** $$R\,\frac{d}{d\theta}\log\pit(a)$$. If action 1 is sampled, $$\frac{d}{d\theta}\log\sigma(\theta)=1-\sigma(\theta)$$, so the estimate is $$1-\sigma(\theta)$$. If action 2 is sampled, $$R=0$$ and the estimate is $$0$$.

**Its average.** $$\sigma(\theta)\cdot(1-\sigma(\theta))+(1-\sigma(\theta))\cdot0$$, the exact gradient.

**At $$\theta=0$$.** The gradient is $$0.25$$, but single samples are $$0.5$$ or $$0$$ with equal probability. The estimate is unbiased, with variance $$0.0625$$, as large as the square of the signal.

</div>

*In code:*

```python
rng = np.random.default_rng(0)
theta = 0.0
p1 = 1 / (1 + np.exp(-theta))            # pi(action 1)
a1 = rng.random(100_000) < p1            # was action 1 sampled?
g = np.where(a1, 1.0 * (1 - p1), 0.0)    # R * d/dtheta log pi(a)
print(f"exact {p1*(1-p1):.4f}  mean {g.mean():.4f}  var {g.var():.4f}")
```

*Output:*

```
exact 0.2500  mean 0.2505  var 0.0625
```

<div class="keyidea" markdown="1">

**Key idea**

The gradient of the expected return is the average of $$\sum_t\grad\log\pit(a_t\given s_t)\,R(\tau)$$ over trajectories sampled from the policy. The environment's probabilities drop out, so sampling is enough.

</div>

**The vanilla method.** Sample trajectories, weight the score of every action by the whole return, average, and step.

**Its limits.** The estimate is very noisy: every action is weighted by the whole return, including rewards that came before it and rewards it could not influence. The next pages turn the theorem into code and then remove that noise.

