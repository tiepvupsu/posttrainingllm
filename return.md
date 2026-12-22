---
layout: "section"
lang: "en"
title: "Reward, return and the RL problem"
slug: "return"
permalink: "/return"
---

In [an MDP](mdp) there is a reward at every step. This page decides how to add them up, and states the problem RL solves.

## The return

The reward $$r_t=r(s_t,a_t,s_{t+1})$$ is a number. The *return* of a trajectory adds rewards up, in one of two standard ways:

$$
\begin{aligned}
\text{finite horizon, undiscounted:}\quad R(\tau)&=\sum_{t=0}^{T-1}r_t,\\
\text{infinite horizon, discounted:}\quad R(\tau)&=\sum_{t=0}^{\infty}\gamma^tr_t,\qquad\gamma\in[0,1).
\end{aligned}
$$

The *discount* $$\gamma$$ serves two purposes.

-   **Mathematically**, it keeps infinite sums finite: if every $$\vert r_t\vert\le r_{\max}$$, then $$\vert R\vert\le r_{\max}/(1-\gamma)$$.
-   **Practically**, it shortens the effective horizon to about $$1/(1-\gamma)$$ steps, which lowers the variance of the return.

We write $$R(\tau)=\sum_t\gamma^tr_t$$ to cover both, with $$\gamma=1$$ and a finite $$T$$ for the first.

## Reward-to-go

The *reward-to-go* from time $$t$$ collects only the rewards still to come:

$$
\hat R_t=\sum_{t'=t}^{T-1}\gamma^{t'-t}r_{t'},\qquad\text{so}\quad R(\tau)=\hat R_0\quad\text{and}\quad\hat R_t=r_t+\gamma\hat R_{t+1}. \label{eq:rtg}
$$

The recursion follows by splitting off the first term: $$\hat R_t=r_t+\gamma\sum_{t'=t+1}^{T-1}\gamma^{t'-t-1}r_{t'}=r_t+\gamma\hat R_{t+1}$$.

<div class="example" markdown="1">

**Example: returns computed backwards**

Rewards $$(r_0,\dots,r_4)=(1,1,1,0,5)$$ with $$\gamma=0.9$$. The recursion, started from $$\hat R_5=0$$ and run backwards, gives

$$
\hat R_4=5,\quad\hat R_3=0+0.9\cdot5=4.5,\quad\hat R_2=1+0.9\cdot4.5=5.05,\quad\hat R_1=5.545,\quad\hat R_0=5.99.
$$

So $$R(\tau)=5.99$$, while the undiscounted sum is $$8$$. The final reward of $$5$$ is worth only $$0.9^4\cdot5=3.28$$ from the start.

</div>

*In code:*

```python
def returns_to_go(rewards, gamma):
    out, running = [], 0.0
    for r in reversed(rewards):   # one backward pass
        running = r + gamma * running
        out.append(running)
    return out[::-1]
print([round(x, 3) for x in returns_to_go([1, 1, 1, 0, 5], 0.9)])
```

*Output:*

```
[5.99, 5.545, 5.05, 4.5, 5.0]
```

## The RL problem

Find a policy that maximizes the expected return:

$$
J(\pi)=\E_{\tau\sim\pi}[R(\tau)],\qquad\pi^\star=\argmax_\pi J(\pi). \label{eq:rl-problem}
$$

<div class="llmlink" markdown="1">

**LLM link**

In LLM post-training the episode is one response: $$s_0$$ is the prompt, each action is a token, $$T$$ is the response length, $$\gamma=1$$, and usually the only nonzero reward arrives at the end. Then $$\hat R_t=R(s_0,\bm a)$$ for every $$t$$: each token's reward-to-go is just the final score. A per-token KL penalty ([the KL-shaped reward](basic-loop#eq:shaped-reward)) adds a small reward at every token.

</div>

<div class="keyidea" markdown="1">

**Key idea**

The return adds up (discounted) rewards; the reward-to-go $$\hat R_t$$ adds up only those still to come, and satisfies $$\hat R_t=r_t+\gamma\hat R_{t+1}$$. RL maximizes the expected return.

</div>

**Its limits.** The return scores a whole episode, after it ends. To give credit step by step, we need to score a state partway through. The next page does that.
