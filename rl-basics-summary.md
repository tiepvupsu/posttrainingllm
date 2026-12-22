---
layout: "section"
lang: "en"
title: "Summary"
slug: "rl-basics-summary"
permalink: "/rl-basics-summary"
---

-   [A language model fits the RL loop](mdp) in two ways. Inside one response, each token is an action and the text so far is the state; the transition appends the token. Across turns of an agent, each response is an action and the environment (a tool, a user) supplies the next state.

-   [An MDP](mdp) adds state dynamics to a bandit. A trajectory's probability factorizes into start, policy and transition terms, and only the policy terms depend on $$\theta$$.

-   [The return](return) $$R(\tau)$$ and the reward-to-go $$\hat R_t$$ sum (discounted) rewards, and $$\hat R_t=r_t+\gamma\hat R_{t+1}$$.

-   [Values](values) $$V^\pi$$, $$Q^\pi$$ and the advantage $$A^\pi=Q^\pi-V^\pi$$ are expected returns; $$\E_{a\sim\pi}[A^\pi(s,a)]=0$$. With a reward only at the end, $$A^\pi(s_t,a_t)=V^\pi(s_{t+1})-V^\pi(s_t)$$, and these add up to $$R-V^\pi(s_0)$$: credit is split among tokens, so a good early step is pushed up even in a response that ended badly.

-   [The Bellman equation](bellman) makes values learnable one step at a time. The TD error $$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$$ trains the critic and is a one-step estimate of the advantage.

-   [Learning $$Q^\star$$ and acting greedily](why-not-q) does not fit language models. Post-training optimizes the policy and uses values only as a baseline or critic.
