---
layout: "section"
lang: "en"
title: "Off-Policy Corrections"
slug: "off-policy"
permalink: "/off-policy"
---

Every method so far assumed that the samples come from the policy being trained. In a real RL system for language models they almost never do: the sampler is a different program from the trainer, and it is often a step or two behind. This chapter measures how far off the samples are, what that does to the gradient, and the corrections that keep training on track.

**The story of this chapter.**

1.  **[Importance sampling for a whole response](is-revisited).** The importance ratio applies to whole responses too. For a response it is a product of one ratio per token, and its variance grows exponentially with length. Per-token ratios do not compound, which is why every method for language models uses them.

2.  **[Truncated importance weights](truncated-is).** Capping a ratio trades a little bias for bounded variance. V-trace and Retrace build this into value targets. The same cap fixes a problem that surprised many teams: the inference engine and the training engine compute slightly different probabilities for the same model.

3.  **[Asynchronous RL](async-rl).** Generating while training is much faster, but the samples come from a policy a few updates old. Decoupled PPO separates the policy that sampled the data from the policy the step is measured against.

4.  **[Better estimators from logged data](ope-estimators).** Self-normalized and doubly robust estimators, support checks and logged probabilities: the tools of off-policy evaluation, and how each maps onto RL for language models.

**What we use from before.** The [importance weight](many-prompts#evaluating-one-policy-with-anothers-samples) $$\pi/\pi_b$$; [PPO's clipped ratio](ppo-clip); [critics and TD errors](critic-targets); and the fact that a response's probability is the product of its [token probabilities](next-token#eq:seq-prob).

**The running example.** The discount prompt of Part I with three answers, A ($25, correct), B ($24) and C ($16), plus the logged-data example from [many prompts](many-prompts#evaluating-one-policy-with-anothers-samples): a behavior policy that chose action 1 with probability $$0.8$$ and action 2 with $$0.2$$, evaluated for a new policy that would choose them with $$0.2$$ and $$0.8$$.
