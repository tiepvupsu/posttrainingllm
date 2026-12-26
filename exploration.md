---
layout: "section"
lang: "en"
title: "Exploration: learning only from what you sample"
slug: "exploration"
permalink: "/exploration"
---

[Baselines](baselines) reduce the noise in the policy gradient, but they do not change what it learns from: the model's own samples. An answer the model never writes is never rewarded, so it is never pushed up. This page measures that cost on the running example, and explains why the classic remedies do not carry over to language models.

## Only sampled answers are reinforced

[The exact gradient](policy-gradient#eq:softmax-exact) shows the cost. The logit of answer $$k$$ moves by

$$
\frac{\partial J}{\partial\theta_k}=\pit(k)\big(\mu_k-J(\theta)\big),
$$

so a good answer is pushed up in proportion to how often the model already writes it.

<div class="example" markdown="1">

**Example: a correct answer the model rarely writes**

With the answer key and the SFT policy $$(0.5,0.3,0.2)$$, A's push is $$0.5(1-0.5)=0.25$$. Suppose instead the model gave A only $$1\%$$: $$\pit=(0.01,0.59,0.40)$$, so $$J=0.01$$. A's push is now $$0.01(1-0.01)\approx0.01$$, $$25$$ times smaller, although A is just as correct.

Sampling makes it worse. A batch of $$8$$ responses contains no A with probability $$0.99^8\approx0.92$$. In such a batch every reward is $$0$$, so every weight $$R-b$$ is $$0$$, with or without a baseline. In $$92\%$$ of the batches the model learns nothing at all.

</div>

So the policy gradient explores only through its own sampling, which tries each answer in proportion to its probability. That is why training samples at temperature $$1$$: greedy decoding returns the same answer every time and gives nothing to compare ([greedy decoding versus sampling](sampling#greedy-decoding-versus-sampling)). The policy gradient can sharpen what the model sometimes gets right. It can hardly discover what the model almost never writes; that has to come from the starting model, which is why post-training starts from [SFT](sft). The same problem returns for hard prompts in GRPO.

## Why the policy gradient carries over

The classic bandit algorithms explore more deliberately. They keep a running average of each answer's reward and a count of how often it was tried, and use them to try answers whose average is still uncertain. UCB adds a bonus to rarely tried answers; Thompson sampling draws a plausible pass rate for each answer from its evidence and tries the highest. On the three-answer example, they can lose less reward while learning than the policy gradient, as a comparison on the running example shows. They do not carry over to language models:

-   **Per-answer statistics need repeats.** An average and a count per answer help only if the same answer comes up again and again. A language model can write about $$\vert\mathcal V\vert^T$$ different responses of $$T$$ tokens, and the same long response is essentially never sampled twice.
-   **Weights generalize.** The policy gradient keeps no per-answer statistics. What it learns is stored in the model's weights, so a better answer to one prompt also shifts the answers to similar prompts.

## Entropy collapse

The price is that a softmax policy has no notion of evidence. Thompson sampling's beliefs narrow only as evidence comes in. A softmax policy narrows whenever the updates push it, and once it has sharpened, it rarely tries anything else, right or wrong. Every other answer is then rarely sampled, so it is rarely updated.

<div class="example" markdown="1">

**Example: sharpening under the noisy judge**

The [REINFORCE run on the noisy judge](policy-gradient#when-the-reward-is-noisy) ends at $$\pit\approx(0.987,0.009,0.004)$$. Its [entropy](entropy-kl#definitions) falls from $$1.03$$ nats at the SFT policy to $$0.08$$. Here that is what we want, because A has the highest pass rate. But the policy now writes B about once in a hundred tries and C once in two hundred, so if one of them were better after all, the model would take a long time to find out.

</div>

This is why RL for language models monitors the policy's entropy: a model whose entropy has collapsed has stopped discovering better answers.

**The limits of sampling as exploration.** Sampling at temperature $$1$$ and monitoring the entropy is the basic recipe. Nothing in it steers exploration toward informative answers, and an answer the starting model almost never writes stays out of reach. The next chapter's penalty for drifting from the starting model also keeps the policy from collapsing too fast. First, [Many prompts](many-prompts) moves from one prompt to a training set.
