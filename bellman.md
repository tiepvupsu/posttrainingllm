---
layout: "section"
lang: "en"
title: "The Bellman equation"
slug: "bellman"
permalink: "/bellman"
---

[Per-token advantages](values) need $$V^\pi$$ at every prefix, and for a real model it must be learned. The Bellman equation is what makes it learnable from one step of experience at a time, instead of waiting for the end of every episode. The idea fits in one sentence: the value of a state is the reward you get now plus the discounted value of where you land next.

## The equations

<div class="theorem theorem-proposition" id="prop:bellman" markdown="1">

**Proposition (Bellman equations)**

For any policy $$\pi$$,

$$
V^\pi(s)=\E_{a\sim\pi(\cdot\given s),\,s'\sim P(\cdot\given s,a)}\big[r(s,a,s')+\gamma V^\pi(s')\big], \label{eq:bellman-v}
$$

$$
Q^\pi(s,a)=\E_{s'\sim P(\cdot\given s,a)}\Big[r(s,a,s')+\gamma\,\E_{a'\sim\pi(\cdot\given s')}[Q^\pi(s',a')]\Big]. \label{eq:bellman-q}
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the Bellman equations**

1. **Split the return.** By [the reward-to-go recursion](return#eq:rtg), $$\hat R_0=r_0+\gamma\hat R_1$$, so $$Q^\pi(s,a)=\E[r_0\given s,a]+\gamma\,\E[\hat R_1\given s_0=s,a_0=a]$$.
2. **Condition on the next state and action.** Given $$s_1=s'$$ and $$a_1=a'$$, the Markov property says the future does not depend on $$(s,a)$$, so $$\E[\hat R_1\given s_1=s',a_1=a']=Q^\pi(s',a')$$.
3. **Average.** Averaging over $$s'\sim P(\cdot\given s,a)$$ and $$a'\sim\pi(\cdot\given s')$$ gives [](#eq:bellman-q).
4. **Average over the first action.** Since $$V^\pi(s)=\E_{a\sim\pi}[Q^\pi(s,a)]$$ ([the identities](values#eq:vq)), averaging [](#eq:bellman-q) over $$a$$ gives [](#eq:bellman-v).

</div>

## Solving it for a small chain

<div class="example" markdown="1">

**Example: two states**

A two-state chain under a fixed policy, with $$\gamma=0.9$$. From state A the agent earns $$1$$ and moves to B. From B it earns $$0$$ and moves to A or stays in B, with probability $$0.5$$ each. [](#eq:bellman-v) gives one linear equation per state:

$$
V(A)=1+0.9\,V(B),\qquad V(B)=0.9\big(0.5\,V(A)+0.5\,V(B)\big).
$$

The second gives $$0.55\,V(B)=0.45\,V(A)$$, so $$V(B)=0.818\,V(A)$$. Substituting into the first, $$V(A)=1+0.736\,V(A)$$, so $$V(A)=3.79$$ and $$V(B)=3.10$$. With $$\vert\mathcal S\vert$$ states this is a linear system of size $$\vert\mathcal S\vert$$, solvable exactly when the transitions are known and the states are few.

</div>

When the state space is large, we can instead treat the right-hand side as an update rule and apply it repeatedly.

<div class="example" markdown="1">

**Example: iterating the Bellman equation**

Apply $$V_{k+1}(s)=\E[r+\gamma V_k(s')]$$ to the same chain, starting from $$V_0=(0,0)$$:

| $$k$$ | 0 | 1 | 2 | 3 | 4 | $$\infty$$ |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| $$V_k(A)$$ | 0 | 1.000 | 1.000 | 1.405 | 1.587 | 3.793 |
| $$V_k(B)$$ | 0 | 0.000 | 0.450 | 0.653 | 0.926 | 3.103 |

Each sweep is a one-step lookahead using the previous estimate. The error shrinks by at least the factor $$\gamma=0.9$$ per sweep, so about $$22$$ sweeps reduce it tenfold.

</div>

## Learning from samples: the TD error

Without the transitions we cannot compute the expectation in [](#eq:bellman-v), but each observed step $$(s_t,a_t,r_t,s_{t+1})$$ gives a one-sample estimate of it. The gap between that estimate and the current value is the *temporal-difference (TD) error*:

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t). \label{eq:td-error}
$$

-   **It trains the critic.** By [](#eq:bellman-v), $$\delta_t$$ averages to zero when $$V=V^\pi$$. So a learned value $$V_\psi$$ is trained by moving $$V_\psi(s_t)$$ toward $$r_t+\gamma V_\psi(s_{t+1})$$: the same "old estimate plus step size times error" update as [the running average](exploration#eq:incremental).
-   **It estimates the advantage.** With the true $$V^\pi$$, $$\E[\delta_t\given s_t,a_t]=r+\gamma\E[V^\pi(s_{t+1})]-V^\pi(s_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)$$. When writing a response, with no reward until the end and $$\gamma=1$$, $$\delta_t=V(s_{t+1})-V(s_t)$$, which is exactly [the per-token advantage](values#eq:token-adv).

<div class="example" markdown="1">

**Example: one TD update**

In the two-state chain, suppose the current estimates are $$V(A)=2$$ and $$V(B)=1$$, and we observe one step from A: reward $$1$$, next state B. The TD error is $$\delta=1+0.9\cdot1-2=-0.1$$. With step size $$0.5$$, $$V(A)$$ moves to $$2+0.5(-0.1)=1.95$$. One observed step was enough to update the estimate; no episode had to finish.

</div>

<div class="keyidea" markdown="1">

**Key idea**

The value of a state is the reward now plus the discounted value of the next state. The TD error $$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$$ trains the critic from single steps, and is a one-step estimate of the advantage.

</div>

**Its limits.** A TD target uses the critic's own estimate of the next state, so the critic's errors leak into the advantages: a bias that the next chapters trade against variance (generalized advantage estimation). Before that, the next page asks why we do not simply learn values and act on them.
