---
layout: "section"
lang: "en"
title: "Actor–Critic and GAE"
slug: "ac"
permalink: "/ac"
---

[REINFORCE](reinforce) waits until the end of an episode and then credits every action with what happened afterwards. An *actor–critic* method lets a learned critic judge each action as soon as it is taken. This chapter builds that critic, turns its predictions into advantages, and shows the one knob, $$\lambda$$, that trades the critic's bias against the noise of sampled returns.

**The story of this chapter.**

1.  **[Training the critic](critic-targets).** A critic $$V_\psi$$ is a regression model, and the only question is what to regress it on: the full return, a one-step target, or something in between. Each choice trades bias against variance.

2.  **[The actor–critic loop](a2c).** With a critic, the policy can be updated every few steps instead of once per episode. We write the algorithm (A2C) and the small design choices around it.

3.  **[Generalized advantage estimation](gae).** Averaging all the $$n$$-step advantages with weights $$\lambda^{n-1}$$ gives a sum of TD errors that is cheap to compute backwards. $$\lambda=0$$ trusts the critic; $$\lambda=1$$ ignores it. This is the advantage PPO uses.

4.  **[The λ dial in practice](gae-experiment).** On a 0.5B language model the critic learns almost nothing, and $$\lambda=1$$ wins. On CartPole, where the critic does learn, $$\lambda=0.95$$ wins.

5.  **[Token-level GAE in PPO-RLHF](ac-llm).** How this runs over the tokens of a response, why a critic is hard to train on language, and why that is the reason GRPO exists.

**What we use from before.** The TD error $$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$$ and the [Bellman equation](bellman); the [advantage](values) $$A^\pi=Q^\pi-V^\pi$$; and the fact that the policy gradient can use [any estimate of the advantage](advantage-forms) as the weight on each action's score.

**The running example.** The two-decision discount prompt ([Values and advantages](values#credit-per-token)): "divide" ($$0.6$$) or "multiply" ($$0.4$$); after "divide", the right answer "$25" ($$5/6$$) or the slip "$24" ($$1/6$$); after "multiply", always "$24". Reward $$1$$ for "$25" at the end, $$\gamma=1$$. True values: $$V(s_0)=0.5$$, $$V(\text{after divide})=0.833$$, $$V(\text{after multiply})=0$$.
