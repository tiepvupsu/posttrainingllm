---
layout: "section"
lang: "en"
title: "Policy Gradients"
slug: "pg"
permalink: "/pg"
---

Part I derived the policy gradient for one action, a whole response, with one reward ([REINFORCE](policy-gradient#reinforce)). [The previous chapter](rl-basics) let each token be an action, with states, a return and values. This chapter derives the policy gradient for a whole trajectory of actions and brings it back to language models.

Every RL method for language models on this site, from PPO-RLHF to GRPO, is one estimator, "raise the log-probability of each action in proportion to how good it was", plus engineering to keep it stable. This chapter builds that estimator.

**The story of this chapter.**

1.  **[The policy gradient for a trajectory](pg-derive).** It follows from the probability of a trajectory and one trick. The environment drops out: we need samples, but no model of the world.

2.  **[From the theorem to code](pg-implement).** We never code the gradient. We build a "surrogate loss" whose gradient is the estimate, and let backpropagation do the rest.

3.  **[The score has mean zero at every state](pg-eglp).** One lemma that justifies every way to make the estimate less noisy.

4.  **[Reward-to-go](reward-to-go).** An action cannot change the rewards before it, so those rewards can be dropped from its weight.

5.  **[Baselines that depend on the state](state-baselines).** Subtract the value of the state from the weight; the best choice is close to $$V^\pi$$.

6.  **[All weights aim at the advantage](advantage-forms).** Every valid weight has the same average and differs only in noise; the advantage is the target.

7.  **[REINFORCE](reinforce).** The full algorithm, run on a 0.5B language model and on CartPole. Adding $$1$$ to every reward stalls learning.

8.  **[Tokens as actions](pg-llm).** For a response with one reward at the end, PPO, RLOO and GRPO differ only in the baseline. A toy model shows what GRPO's choice does.

The chapter follows Part 3 of OpenAI's *Spinning Up*, "Intro to Policy Optimization" ([Achiam 2018](#ref-achiam2018spinningup)), and proves the results it states without proof.

**The running example.** The discount prompt written as two decisions, from [Values and advantages](values#credit-per-token): first the model writes "divide" ($$0.6$$) or "multiply" ($$0.4$$); after "divide" it writes the right answer "$25" ($$5/6$$) or slips to "$24" ($$1/6$$); after "multiply" it always writes "$24". The reward is $$1$$ for "$25" and $$0$$ otherwise. The values are $$V(s_0)=0.5$$ and $$V(\text{after divide})=0.833$$.

## References

Achiam, Joshua. 2018. "Spinning up in Deep Reinforcement Learning." <https://spinningup.openai.com>.
{: #ref-achiam2018spinningup .csl-entry}
