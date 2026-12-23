---
layout: "section"
lang: "en"
title: "Generalized advantage estimation"
slug: "gae"
permalink: "/gae"
---

[A2C](a2c) uses the one-step advantage $$\delta_t$$, which trusts the critic fully. This page builds an advantage from every look-ahead $$n$$ at once, with one parameter $$\lambda$$ to choose how much to trust the critic.

## From n-step targets to a sum of TD errors

Each [$$n$$-step target](critic-targets#eq:nstep) $$y^{(n)}_t$$ gives an advantage estimate $$\hat A^{(n)}_t=y^{(n)}_t-V(s_t)$$: $$n$$ real rewards, then the critic's guess, minus the critic's guess for now. Write $$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$$ for the TD errors along the trajectory, all with the same critic $$V$$. *Generalized advantage estimation* (GAE) ([Schulman and others 2016](#ref-schulman2016gae)) averages all the $$\hat A^{(n)}_t$$ with geometric weights, and the result is a simple sum:

$$
\hat A^{\text{GAE}(\gamma,\lambda)}_t=\sum_{k\ge0}(\gamma\lambda)^k\,\delta_{t+k}. \label{eq:gae}
$$

<div class="derivation" markdown="1">

**Step by step: GAE as a sum of TD errors**

1. **An $$n$$-step advantage is a sum of $$n$$ TD errors.** For $$n=2$$,

    $$
    \begin{aligned}
    \delta_t+\gamma\delta_{t+1}&=\big(r_t+\gamma V(s_{t+1})-V(s_t)\big)\\
    &\quad+\gamma\big(r_{t+1}+\gamma V(s_{t+2})-V(s_{t+1})\big)\\
    &=r_t+\gamma r_{t+1}+\gamma^2V(s_{t+2})-V(s_t)\\
    &=y^{(2)}_t-V(s_t).
    \end{aligned}
    $$

    The $$\gamma V(s_{t+1})$$ terms cancel. The same cancellation works for any $$n$$: $$\hat A^{(n)}_t=\sum_{k=0}^{n-1}\gamma^k\delta_{t+k}$$.

2. **Average over $$n$$ with weights $$(1-\lambda)\lambda^{n-1}$$.** For $$\lambda\in[0,1)$$ these weights are positive and sum to $$1$$:

    $$
    \hat A^{\text{GAE}}_t=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}\hat A^{(n)}_t
    =(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}\sum_{k=0}^{n-1}\gamma^k\delta_{t+k}.
    $$

3. **Swap the sums.** The term $$\gamma^k\delta_{t+k}$$ appears in every $$\hat A^{(n)}_t$$ with $$n>k$$, so its total weight is $$(1-\lambda)\sum_{n=k+1}^{\infty}\lambda^{n-1}=(1-\lambda)\frac{\lambda^k}{1-\lambda}=\lambda^k$$. This gives [](#eq:gae).

</div>

**Computing it backwards.** Splitting off the first term of [](#eq:gae) gives a recursion,

$$
\hat A_t=\delta_t+\gamma\lambda\,(1-\text{end}_t)\,\hat A_{t+1}, \label{eq:gae-rec}
$$

started from $$\hat A=0$$ after the last step. The factor $$1-\text{end}_t$$ stops credit from flowing across an episode boundary inside the buffer. One backward pass computes every $$\hat A_t$$, at the same cost as REINFORCE's rewards-to-go.

The critic's target is then $$y_t=\hat A_t+V(s_t)$$, called the *$$\lambda$$-return*. The two ends of the dial are familiar:

-   **$$\lambda=0$$:** $$\hat A_t=\delta_t$$, the one-step advantage of A2C. Lowest variance, most dependent on the critic.
-   **$$\lambda=1$$:** the sum telescopes all the way (step 1 with $$n=\infty$$), and $$\hat A_t=\hat R_t-V(s_t)$$, the advantage of REINFORCE with a baseline. No bias from the critic, highest variance.

Typical values are $$\lambda=0.95$$ with $$\gamma=0.99$$.

## The roles of γ and λ

Both numbers multiply in [](#eq:gae), so both shorten how far ahead an action looks for its credit: a TD error $$k$$ steps later is down-weighted by $$(\gamma\lambda)^k$$. With $$\gamma=0.99$$ and $$\lambda=0.95$$, $$\gamma\lambda=0.94$$, and the weight halves about every $$11$$ steps ($$0.94^{11}\approx0.5$$). But they do different jobs.

-   **$$\gamma$$ is part of the problem.** It defines the [return](return) being maximized. Lowering it changes which policy is best: a far-away reward is worth less.
-   **$$\lambda$$ is part of the estimator.** If the critic were exact, every $$\lambda$$ would give an unbiased estimate of the same advantage $$A^\pi(s_t,a_t)$$; only the variance would change. $$\lambda<1$$ adds bias only through the critic's errors.

So $$\gamma$$ is tuned for what you want, and $$\lambda$$ for how much you trust $$V_\psi$$.

## GAE on the discount prompt

<div class="example" markdown="1">

**Example: three values of λ, two critics**

Two decisions, $$\gamma=1$$, $$V(s_0)=0.5$$, reward at the end. The true advantage of "divide" is $$+0.33$$. By [](#eq:gae-rec), the advantage of the first token is $$\hat A_0=\delta_0+\lambda\delta_1$$.

**Perfect critic, $$V(\text{after divide})=0.833$$.** $$\delta_0=0.833-0.5=+0.33$$. On the response "divide, $24", $$\delta_1=0-0.833=-0.83$$, so

$$
\lambda=0:\ +0.33,\qquad \lambda=0.5:\ 0.33-0.42=-0.08,\qquad \lambda=1:\ 0.33-0.83=-0.50 .
$$

$$\lambda=0$$ gives "divide" its exact credit; $$\lambda=1$$ blames it for the slip that came later. On "divide, $25", $$\delta_1=1-0.833=+0.17$$ and $$\lambda=1$$ gives $$+0.50$$ instead, so on average all three are right. They differ in how much they swing.

**Wrong critic, $$V(\text{after divide})=0.6$$.** Now $$\delta_0=+0.10$$, and $$\lambda=0$$ says "divide" is worth $$+0.10$$ every time: no noise, but wrong. Averaging over the two endings ($$5/6$$ and $$1/6$$):

|                                                   | $$\lambda=0$$ | $$\lambda=0.5$$ | $$\lambda=1$$ |
|:--------------------------------------------------|:-------------:|:---------------:|:-------------:|
| average $$\hat A(\text{divide})$$, perfect critic |   $$+0.33$$   |    $$+0.33$$    |   $$+0.33$$   |
| average $$\hat A(\text{divide})$$, wrong critic   |   $$+0.10$$   |    $$+0.22$$    |   $$+0.33$$   |
| variance (either critic)                          |     $$0$$     |    $$0.035$$    |   $$0.139$$   |

$$\lambda$$ moves smoothly between "trust the critic" (no variance, all of its bias) and "ignore it" (no bias, all of the noise).

</div>

*In code:*

```python
def gae(r, v, lam, gamma=1.0):  # len(v) = len(r) + 1
    delta = r + gamma * v[1:] - v[:-1]
    A, out = 0.0, []
    for d in delta[::-1]:       # backwards recursion
        A = d + gamma * lam * A
        out.append(A)
    return np.array(out[::-1])

p = 5 / 6                       # P(right | divide)
for V_d in [5 / 6, 0.6]:        # perfect, then wrong critic
    print(f"critic V(divide) = {V_d:.2f}; A(divide):")
    for lam in [0, 0.5, 1]:
        # first-token advantage after the right / wrong answer
        a = [gae(np.array([0.0, R]), np.array([0.5, V_d, 0]),
                 lam)[0] for R in (1.0, 0.0)]
        m = p * a[0] + (1 - p) * a[1]
        var = p * a[0]**2 + (1 - p) * a[1]**2 - m**2
        print(f"  lam={lam}: mean {m:+.2f}, var {var:.3f}")
```

*Output:*

```
critic V(divide) = 0.83; A(divide):
  lam=0: mean +0.33, var 0.000
  lam=0.5: mean +0.33, var 0.035
  lam=1: mean +0.33, var 0.139
critic V(divide) = 0.60; A(divide):
  lam=0: mean +0.10, var 0.000
  lam=0.5: mean +0.22, var 0.035
  lam=1: mean +0.33, var 0.139
```

## Truncation and the time-limit bug

The factor $$1-\text{end}_t$$ in [](#eq:gae-rec) must be $$0$$ only at a real termination. Three cuts are not terminations ([critic targets](critic-targets#two-implementation-rules)):

-   **The rollout buffer is full.** The last step's TD error uses $$V_\psi$$ of the next state. In code: `last_value = value(next_obs)`, unless the last step ended the episode.
-   **A time limit.** CartPole stops at $$500$$ steps whether or not the pole is up. If the code treats that stop as a failure, the critic learns that states near step $$500$$ are worth nothing, though they look exactly like states at step $$50$$, which are worth almost $$100$$. The critic sees the same state with two different targets, and its errors leak into every advantage. The fix is one line: at a truncation, add $$\gamma V_\psi(s_T)$$ to the last reward and then treat the step as an end. Gymnasium returns `terminated` and `truncated` separately for this reason ([Pardo and others 2018](#ref-pardo2018)).
-   **A token limit.** The language-model twin: a response cut at `max_new_tokens` has not finished, but the checker sees no final answer and scores it $$0$$, exactly like a wrong answer. The policy then learns that long reasoning is bad, when it was only unfinished. [Responses that hit the length limit](training-samples#responses-that-hit-the-length-limit) lists the common fixes: leave truncated responses out of the loss, or give them a mild length penalty instead of the full failure reward ([Yu and others 2025](#ref-yu2025dapo)).

<div class="keyidea" markdown="1">

**Key idea**

GAE is $$\hat A_t=\sum_k(\gamma\lambda)^k\delta_{t+k}$$, computed backwards as $$\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}$$. $$\lambda=0$$ is A2C, $$\lambda=1$$ is REINFORCE with a baseline; $$\lambda$$ sets how much the estimator trusts the critic, $$\gamma$$ sets what is being maximized.

</div>

**The vanilla method.** A2C with GAE advantages, $$\lambda=0.95$$, $$\gamma=0.99$$, and critic targets $$\hat A_t+V_\psi(s_t)$$. This is the advantage side of PPO.

**Its limits.** The right $$\lambda$$ depends on how good the critic is, which is not known in advance, and the critic's bias is still there for any $$\lambda<1$$. The next page measures both on a language model and on CartPole.

## References

Pardo, Fabio, Arash Tavakoli, Vitaly Levdik, and Petar Kormushev. 2018. "Time Limits in Reinforcement Learning." In *International Conference on Machine Learning*.
{: #ref-pardo2018 .csl-entry}

Schulman, John, Philipp Moritz, Sergey Levine, Michael Jordan, and Pieter Abbeel. 2016. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." In *International Conference on Learning Representations*.
{: #ref-schulman2016gae .csl-entry}

Yu, Qiying, and others. 2025. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." *arXiv Preprint arXiv:2503.14476*.
{: #ref-yu2025dapo .csl-entry}
