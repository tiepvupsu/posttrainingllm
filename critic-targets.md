---
layout: "section"
lang: "en"
title: "Training the critic"
slug: "critic-targets"
permalink: "/critic-targets"
---

A critic is a learned $$V_\psi(s)\approx V^\pi(s)$$: a network that predicts the expected return from a state ([values](values)). This page decides what to train it on.

## A regression with a chosen target

The critic is an ordinary regression model. For each visited state $$s_t$$ we choose a *target* $$y_t$$, a number whose average should be $$V^\pi(s_t)$$, and minimize

$$
\mathcal L_V(\psi)=\frac1T\sum_t\big(V_\psi(s_t)-y_t\big)^2 . \label{eq:value-loss}
$$

Everything on this page is about the choice of $$y_t$$.

## Three targets

1.  **The Monte Carlo return.** $$y_t=\hat R_t$$, the [reward-to-go](return#eq:rtg) actually observed.
    -   Its average is $$V^\pi(s_t)$$ by definition, so it is *unbiased*.
    -   It sums every random reward and every random action until the end, so it is noisy, and it is known only when the episode ends.
    -   [REINFORCE](reinforce) with a learned baseline uses this target.

2.  **The one-step TD target.** $$y_t=r_t+\gamma V_\psi(s_{t+1})$$. It keeps one real reward and replaces everything after by the critic's own guess.
    -   Regressing on it moves $$V_\psi(s_t)$$ a little in the direction of the [TD error](bellman#eq:td-error) $$\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t)$$.
    -   It contains only one random reward and one random transition, so it has low variance, and it is available after one step.
    -   It is right on average only if $$V_\psi(s_{t+1})$$ is right, so it is *biased* whenever the critic is wrong. Building the target for one estimate from another estimate is called *bootstrapping*.

3.  **The $$n$$-step target.** Look $$n$$ steps ahead, then bootstrap:

    $$
    y^{(n)}_t=r_t+\gamma r_{t+1}+\dots+\gamma^{n-1}r_{t+n-1}+\gamma^nV_\psi(s_{t+n}). \label{eq:nstep}
    $$

    If the episode ends before $$t+n$$, the sum stops there and there is no bootstrap term. $$n=1$$ is the TD target and $$n=\infty$$ is the Monte Carlo return, so $$n$$ is a dial between them.

<div class="keyidea" markdown="1">

**Key idea**

Every critic target is "some real rewards, then the critic's guess for the rest". More real rewards means less bias and more noise; more guess means less noise and more bias.

</div>

## Three targets for one state

<div class="example" markdown="1">

**Example: three targets for $$V(s_0)$$ on the discount prompt**

The true value is $$V(s_0)=0.5$$. The first step ("divide" or "multiply") has no reward.

**Monte Carlo.** $$y_0=R\in\{0,1\}$$, each with probability $$0.5$$. Mean $$0.5$$, variance $$0.5-0.5^2=0.25$$.

**TD with a perfect critic.** $$y_0=0+V_\psi(s_1)$$: $$0.833$$ with probability $$0.6$$, $$0$$ with probability $$0.4$$.

-   Mean $$0.6\times0.833=0.5$$: unbiased.
-   Variance $$0.6\times0.833^2-0.5^2=0.417-0.25=0.167$$, a third less than Monte Carlo. The coin flip after "divide" has been averaged out by the critic.

**TD with a wrong critic.** Suppose the critic has not finished learning and says $$V_\psi(\text{after divide})=0.6$$. Then $$y_0$$ is $$0.6$$ or $$0$$.

-   Mean $$0.6\times0.6=0.36$$.
-   Variance $$0.6\times0.6^2-0.36^2=0.086$$, lower still, but centered on the wrong value. Trained on this target, $$V_\psi(s_0)$$ converges to $$0.36$$, not $$0.5$$. The error downstream has been copied upstream.

</div>

The wrong critic is not a corner case. At the start of training every $$V_\psi$$ is wrong, and in a long episode the error at one state feeds the target of the state before it, step after step. This is why the next pages keep a dial between the two extremes rather than picking one.

## Two implementation rules

**The target is a constant.** With a bootstrapped target, the gradient of [](#eq:value-loss) flows only through $$V_\psi(s_t)$$, not through the $$V_\psi(s_{t+1})$$ inside $$y_t$$. In code the target is computed under `torch.no_grad()` or `.detach()`ed. Letting the gradient through would also pull $$V_\psi(s_{t+1})$$ toward $$V_\psi(s_t)$$, and the regression would chase itself. This is called a *semi-gradient* method.

**Termination is not truncation.**

-   **At a real end** (the pole fell, the response emitted its end-of-sequence token) there is no future, so the target uses $$V(s_{\text{end}})=0$$.
-   **At a cut** (a time limit, or a full rollout buffer) the future still exists, and the target must bootstrap from $$V_\psi$$ of the state where the cut happened.

[GAE](gae#truncation-and-the-time-limit-bug) shows how to do this in one line, and [the CartPole run](gae-experiment#cartpole) measures what happens if you get it wrong.

**The vanilla method.** Fit $$V_\psi$$ by squared error to a detached target: the Monte Carlo return for no bias, or the TD target for low noise.

**Its limits.** Neither extreme is right everywhere: Monte Carlo is noisy and late, TD copies the critic's errors. The next pages put the critic next to the policy, then build one estimator that spans the whole dial.
