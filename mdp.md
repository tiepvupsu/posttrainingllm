---
layout: "section"
lang: "en"
title: "The loop and the Markov decision process"
slug: "mdp"
permalink: "/mdp"
---

A [bandit](policy-gradient#when-the-reward-is-noisy) has one decision and no consequences. This page lets decisions follow one another, each changing what the agent sees next.

## The agent–environment loop

At each step $$t$$:

1.  the agent sees a state $$s_t$$;
2.  it picks an action $$a_t\sim\pit(\cdot\given s_t)$$;
3.  the environment returns a reward $$r_t$$ and the next state $$s_{t+1}$$.

The goal is to make the sum of rewards large. A *trajectory* (also called an episode or rollout) is the sequence $$\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\dots,s_T)$$.

**Two loops for a language model.**

-   **Token level.** The state is the prompt plus the tokens so far, the action is the next token, and the "environment" just appends the token ([Autoregressive sampling](sampling#autoregressive-sampling)). Nothing outside the model changes.
-   **Turn level.** In an agent, each action is a whole message or tool call, and the environment is real: a code interpreter returns output, a search engine returns pages, a user replies.

## The Markov decision process

<div class="theorem theorem-definition" id="def:mdp" markdown="1">

**Definition (Markov decision process)**

A *Markov decision process* (MDP) is made of a state space $$\mathcal S$$, an action space $$\mathcal A$$, a *transition* distribution $$P(s'\given s,a)$$ over the next state, a reward function $$r(s,a,s')$$, a distribution $$\rho_0$$ of the first state, and a discount $$\gamma\in[0,1]$$. The *Markov property* is that the next state depends on the past only through the current state and action: $$\Pr[s_{t+1}\given s_0,a_0,\dots,s_t,a_t]=P(s_{t+1}\given s_t,a_t)$$.

</div>

The current state summarizes everything about the past that matters for the future. A language model's token-level state is Markov by construction, because it *is* the whole text so far.

Bandits are special cases:

-   a [contextual bandit](many-prompts#the-contextual-bandit) is an MDP whose next state ignores the action: $$P(s'\given s,a)=d(s')$$;
-   a $$K$$-armed bandit is the further special case with a single state.

## The probability of a trajectory

Given a policy, the probability of a $$T$$-step trajectory factorizes into one term for the start, one per action and one per transition:

$$
P(\tau\given\theta)=\rho_0(s_0)\prod_{t=0}^{T-1}\pit(a_t\given s_t)\,P(s_{t+1}\given s_t,a_t). \label{eq:traj}
$$

Only the middle factors depend on $$\theta$$. This is the starting point of the general policy gradient in the next chapter.

<div class="example" markdown="1">

**Example: the probability of a short trajectory**

A two-step episode: $$s_0$$ is drawn with $$\rho_0(s_0)=0.5$$; the policy pushes right with probability $$0.7$$; the environment moves to $$s_1$$ with probability $$0.9$$; the policy pushes left with probability $$0.4$$; the environment ends in $$s_2$$ with probability $$1$$. Then

$$
P(\tau\given\theta)=0.5\times0.7\times0.9\times0.4\times1=0.126.
$$

Only $$0.7$$ and $$0.4$$ depend on $$\theta$$, so $$\grad\log P(\tau\given\theta)=\grad\log\pit(\text{right}\given s_0)+\grad\log\pit(\text{left}\given s_1)$$: the environment's factors vanish from the gradient.

</div>

<div class="llmlink" markdown="1">

**LLM link: tokens and turns**

At the token level, the transition is *deterministic*: $$s_{t+1}=(s_t,a_t)$$, so $$P$$ puts all its mass on one next state, and [](#eq:traj) reduces to the product of token probabilities ([the probability of a whole response](next-token#eq:seq-prob)). At the turn level, transitions are random: the same tool call can return different results, and a user can reply in many ways. Multi-turn agents are the first LLM setting with transitions the agent does not control.

</div>

<div class="keyidea" markdown="1">

**Key idea**

An MDP is a bandit whose actions also change the next state. The probability of a trajectory is a product of start, policy and transition terms, and only the policy terms depend on $$\theta$$.

</div>

**Its limits.** The MDP says how the world moves, not what the agent is trying to maximize when rewards arrive over many steps. The next page adds them up.
