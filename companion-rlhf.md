---
layout: "section"
lang: "en"
title: "RLHF: a reward model from comparisons"
slug: "companion-rlhf"
permalink: "/companion-rlhf"
---

People say which of two responses is better; a reward model learns those judgments; RL optimizes against it.

## The method

**Idea.** Fit a reward model to human comparisons, then run KL-penalized RL (usually PPO) against it.

**Key equation (the reward model).**

$$
P(\bm a_w\succ\bm a_l\given s_0)=\sigma\big(r_\phi(s_0,\bm a_w)-r_\phi(s_0,\bm a_l)\big) \label{eq:bt}
$$

$$
\mathcal L_{\text{RM}}=-\E\log\sigma\big(r_\phi(s_0,\bm a_w)-r_\phi(s_0,\bm a_l)\big) \label{eq:rm-loss}
$$

<div class="llmlink" markdown="1">

**In words**

The Bradley–Terry model: the chance a person prefers $$\bm a_w$$ depends only on the difference of the two scores, through a sigmoid. Equal scores give $$50/50$$; a difference of $$2$$ gives about $$88\%$$. Training pushes the winner's score above the loser's. Only differences are learned, so the scale and offset of $$r_\phi$$ are arbitrary; $$\beta$$ absorbs the scale.

</div>

## Pros and cons

**Pros**

-   Works where no checker exists: helpfulness, style, safety.
-   Judging is easier than writing, so the model can surpass the people labeling it.
-   The reward model scores new responses, so RL can explore online.

**Cons**

-   Reward hacking: the policy finds where $$r_\phi$$ is wrong. In the book's notebook, test accuracy fell from $$28.5\%$$ to $$11\%$$ while the learned reward rose.
-   Reward-model accuracy is bounded by how often annotators agree, and it is lower on the policy's own outputs.
-   Length bias: longer answers win comparisons, so the policy writes longer.
-   The most expensive pipeline: labels, a reward model, and PPO's four networks.

**Use it when** the task is open-ended with no checker, and the budget allows online RL. On the running example the optimum at $$\beta=1$$ with $$r_\phi=(2,1,0)$$ reaches $$0.78$$, below the $$0.95$$ of the answer key, because $$r_\phi$$ partly rewards B.

## Typical failures

-   The Goodhart curve: the proxy reward keeps rising while true quality peaks and falls. Choose checkpoints by a held-out judge or human evaluation, never by the training reward.
-   Growing length, sycophancy, hedging. Report length-controlled win rates.
-   Mitigations: a KL budget, early stopping, reward-model ensembles (they help only with errors the members do not share), fresh labels on the policy's outputs, and verifiers where possible.

In the book: [RLHF: the pipeline](rlhf), [The reward model](reward-model), [RL against a learned reward](rlhf-hacking), [The cost of RLHF](rlhf-cost). Reward models in practice and reward overoptimization have their own chapters in the book, not yet on this site.
