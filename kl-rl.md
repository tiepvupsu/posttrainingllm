---
layout: "section"
lang: "en"
title: "RL with a KL Penalty"
slug: "kl-rl"
permalink: "/kl-rl"
---

[The policy gradient with a baseline](many-prompts) raises the expected reward, but nothing stops it from moving the model anywhere that pays. This chapter adds a penalty for moving, builds the basic RL loop around it, and refines the loop into GRPO, the algorithm behind today's reasoning models.

**The story of this chapter.**

1.  **[The KL-regularized objective](kl-objective).** Maximize the reward minus a penalty for drifting from the SFT model, measured by a KL divergence.

2.  **[Forward versus reverse KL](forward-reverse-kl).** SFT and RL use the KL in opposite directions. SFT covers everything the data does; RL commits to the best answers.

3.  **[Where the objective ends up](kl-optimum).** A closed form: the SFT model, reweighted by $$e^{R/\beta}$$.

4.  **[Estimating the KL from samples](kl-estimators).** The closed form cannot be computed for a real model, so we train toward it. The KL is estimated token by token from the model's own samples.

5.  **[The basic RL loop](basic-loop).** Sample, score with a KL-shaped reward, subtract a baseline, take a policy-gradient step. On the running example it converges to the closed form.

6.  **[Verifiable rewards](rlvr).** Use a program that checks the answer as the reward.

7.  **[GRPO](grpo).** A baseline computed from a group of samples of the same prompt, and what it optimizes.

8.  **[Reasoning models and the limits of the loop](rlvr-limits).** What long RL runs on checkable tasks produce, and what the loop still cannot do.

The chapter ends where checkers run out: most tasks, such as writing a helpful answer, have no answer key. The next chapter learns a reward from human comparisons instead.

**The running example.** The [discount prompt](next-token#running-example) with answers A (correct), B and C, the SFT model $$\pi_{\text{SFT}}=(0.5,0.3,0.2)$$ and the answer key's reward $$R=(1,0,0)$$.
