---
layout: "section"
lang: "en"
title: "Why not learn values and act greedily?"
slug: "why-not-q"
permalink: "/why-not-q"
---

We now have [values](values) and [the Bellman equation](bellman) to learn them. Classic RL goes one step further and uses values to choose actions directly, with no policy network at all. This page explains that route in brief, and why post-training of language models does not take it.

## The value-based route

Let $$Q^\star(s,a)$$ be the best expected return achievable after taking $$a$$ in $$s$$. If we knew it, acting would be easy: in each state, pick $$\argmax_aQ^\star(s,a)$$. *Q-learning* learns $$Q^\star$$ from samples with a TD update toward the best next action:

$$
Q(s,a)\gets Q(s,a)+\alpha\Big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\Big], \label{eq:qlearning}
$$

with step size $$\alpha$$. DQN replaces the table by a neural network; this is how RL learned to play Atari games ([Mnih and others 2015](#ref-mnih2015)).

<div class="example" markdown="1">

**Example: one Q-learning update**

The agent is in $$s$$, takes $$a$$, receives $$r=1$$ and lands in $$s'$$. Current estimates: $$Q(s,a)=2$$ and $$\max_{a'}Q(s',a')=3$$. With $$\gamma=0.9$$ and $$\alpha=0.1$$, the target is $$1+0.9\cdot3=3.7$$, the TD error is $$3.7-2=1.7$$, and the update gives $$Q(s,a)=2+0.1\cdot1.7=2.17$$. Like a running average, it moves a tenth of the way toward the target. Unlike it, the target is itself an estimate, so errors in $$Q(s',\cdot)$$ flow back into $$Q(s,a)$$.

</div>

## Why it does not fit language models

The reasons echo why per-answer bandit methods lost out in [exploration](exploration#why-the-policy-gradient-carries-over).

1.  **The action space is huge and states never repeat.** A network would need accurate values for every one of about $$150{,}000$$ tokens at every prefix, and the same prefix is essentially never seen twice.
2.  **The pretrained model is already a policy.** Its logits are a good $$\pit$$ from day one. There is no comparably good $$Q$$ function to start from.
3.  **The max over noisy estimates is biased upward.** $$\E[\max_a\hat Q_a]\ge\max_a\E[\hat Q_a]$$, and the bias grows with the number of actions: the same effect as [picking the best average](exploration#estimating-an-arms-mean) and the [winner's curse](best-of-n#with-a-learned-scorer-the-winners-curse).
4.  **Rewards come at the end.** A TD update moves a final reward back one step per update, while the plain return of a response is exact when $$\gamma=1$$.
5.  **The KL anchor is a constraint on the policy.** Staying close to the reference ([the KL-regularized objective](kl-objective)) is natural to express for $$\pit$$, not for $$Q$$.

So post-training optimizes the policy directly, as in Part I, and uses values only to *help* it: as a baseline, or as a critic that assigns per-token advantages. Methods that learn both a policy and a value function are called *actor–critic* methods; PPO is one.

<div class="keyidea" markdown="1">

**Key idea**

Q-learning learns the value of every action and acts greedily. For language models (a huge action space, no repeated states, a good pretrained policy, rewards at the end) we optimize the policy instead and use values only as a baseline or critic.

</div>

**Where this leads.** The next chapter derives the general policy gradient for many steps, where values enter as baselines and advantages.

## References

Mnih, Volodymyr, and others. 2015. "Human-Level Control Through Deep Reinforcement Learning." *Nature* 518: 529–33.
{: #ref-mnih2015 .csl-entry}
