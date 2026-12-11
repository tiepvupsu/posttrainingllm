---
layout: "section"
lang: "en"
title: "Learning from Preferences, and Beyond"
slug: "preferences"
permalink: "/preferences"
---

[The RL loop](basic-loop) needs a reward for every sampled response, and [verifiers](rlvr) exist only for checkable tasks. Most tasks have no answer key, but people can say which of two answers is better. This chapter learns from those comparisons, then looks at cheaper ways to get the same behavior.

**The story of this chapter.**

1.  **[RLHF](rlhf).** The three-stage pipeline: SFT, a reward model, RL.

2.  **[The reward model](reward-model).** Learn a score from human comparisons with the Bradley–Terry model, which is logistic regression on score differences.

3.  **[RL against a learned reward](rlhf-hacking).** Plug the reward model into the RL loop. It works, but a learned reward can be hacked.

4.  **[The cost of RLHF](rlhf-cost).** Up to four large models in memory, and what each later method removes.

5.  **[DPO](dpo).** Use the closed-form optimum to skip the reward model and the sampling: one loss on a fixed dataset, as simple as SFT.

6.  **[AI feedback](ai-feedback).** Comparisons are still expensive to collect, so let a model judge instead. The policy then optimizes the judge, biases included.

7.  **[Distillation](distillation) and [best-of-$$N$$](best-of-n).** Two ways to spend compute differently: copy a strong model into a cheap one, or skip training and pick the best of several samples when answering.

8.  **[Putting it together](recipes).** How real recipes stack these stages, when you need RL at all, and why RL can beat its demonstrations.

Every method in this part treats a whole response as one action with one reward, the [bandit view](bandit). Part II splits the response into tokens.

**The running example.** The [discount prompt](next-token#running-example), with the SFT model $$\pi_{\text{SFT}}=(0.5,0.3,0.2)$$ over answers A (correct), B and C. People compare pairs of answers, and a reward model trained on their choices scores them $$r_\phi=(2,1,0)$$.
