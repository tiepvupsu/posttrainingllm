---
layout: "section"
lang: "en"
title: "Trust Regions and PPO"
slug: "ppo"
permalink: "/ppo"
---

[Policy gradients](pg) and [GAE](gae) give good estimates of which way to move. They do not say how far. In RL a step that goes too far is worse than one bad update: the damaged policy collects the next batch of data. This chapter is about controlling the size of a policy update, from the theory that says why it matters to PPO, the algorithm behind RLHF.

**The story of this chapter.**

1.  **[Why step size is the real problem](step-size).** One oversized step can collapse a policy onto a wrong answer, and the collapsed policy rarely samples the data that would fix it. An exact identity for the change in return gives a *surrogate* objective with an importance ratio, which is trustworthy only near the current policy.

2.  **[Natural gradient and TRPO](trpo).** Measure step size by the KL between policies instead of by distance in parameters. On the running example this turns a vanishing gradient into a strong one. TRPO solves the constrained problem with second-order machinery.

3.  **[PPO: the clipped ratio](ppo-clip).** Replace the constraint by a clip on the ratio, and reuse each batch for several passes. We work out exactly what the clip does and what it does not guarantee.

4.  **[Implementation details and diagnostics](ppo-details).** The handful of choices that matter, and the four numbers to watch during a run.

5.  **[What the clip buys](ppo-experiment).** On a 0.5B language model, four passes without the clip destroy the run in ten steps; with it, four passes are safe but no better than one. On CartPole the clipped passes do pay.

6.  **[PPO-RLHF and GRPO](ppo-llm).** The full PPO-RLHF loop, and GRPO as PPO without a critic.

**What we use from before.** The [importance ratio](many-prompts#evaluating-one-policy-with-anothers-samples), which reweights samples from one policy to evaluate another; [advantages](values) and [GAE](gae); and the [KL divergence](kl-objective).

**The running example.** The [discount prompt](next-token#running-example) of Part I with three answers: A ($25, correct), B ($24, wrong), C ($16, wrong). The policy is a softmax over three logits, starting at $$\pit=(0.5,0.3,0.2)$$, with rewards $$\mu=(1,0,0)$$.
