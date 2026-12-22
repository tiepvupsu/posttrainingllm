---
layout: "section"
lang: "en"
title: "The KL-regularized objective"
slug: "kl-objective"
permalink: "/kl-objective"
---

[The previous chapter](policy-gradient-intro) ended with a working policy gradient. Nothing in it limits how far the model moves; this page adds a penalty for moving.

## Reward minus a KL penalty

The policy $$\pit$$ starts as a copy of the SFT model, and a frozen copy of the SFT model is kept as the *reference policy* $$\pi_{\text{ref}}$$ ([KL between two models](entropy-kl#kl-between-two-models-token-by-token)). In the running example both start at $$(0.5,0.3,0.2)$$; the reference stays there for the whole run, while the policy moves. Training maximizes the reward while staying close to the reference:

$$
\max_\theta\ \E_{s_0}\Big[\E_{\bm a\sim\pit(\cdot\given s_0)}[R(s_0,\bm a)]-\beta\,\KL\big(\pit(\cdot\given s_0)\,\Vert\,\pi_{\text{ref}}(\cdot\given s_0)\big)\Big]. \label{eq:kl-rl}
$$

-   The first term is the expected reward $$J$$ of [the policy gradient](policy-gradient#the-goal). $$R$$ is any score of a whole response: in this chapter the answer key $$R=(1,0,0)$$.
-   The second term is a penalty for drifting from the reference, weighted by a coefficient $$\beta\ge0$$.

## What goes wrong without the penalty

Without the penalty, nothing stops the policy from moving anywhere that raises the reward. Typical results:

-   **Collapse.** The policy produces nearly the same response to every prompt, and loses the variety that exploration needs ([Exploration](exploration#why-the-policy-gradient-carries-over)).
-   **Drift.** The text becomes unnatural: repeated phrases, odd formatting, a different language.
-   **Reward hacking.** When the reward is imperfect, the policy finds responses that score high but are worse.

A program that checks a math answer is hard to hack, so with such rewards the penalty matters less, and many recent recipes set $$\beta$$ small or even $$0$$ ([Yu and others 2025](#ref-yu2025dapo)). With a reward learned from human judgments it matters a great deal.

<div class="example" markdown="1">

**Example: the reward alone ends at one answer**

With the answer key and no penalty ($$\beta=0$$), the best policy is $$(1,0,0)$$: always A. That is the right answer here, but the same pressure applied to a flawed reward drives the policy all the way to whatever the flaw rewards, with nothing pulling back. With the penalty, the policy is paid for reward and charged for every nat it moves away from $$(0.5,0.3,0.2)$$, so it stops somewhere in between. [Where the objective ends up](kl-optimum) computes exactly where.

</div>

## Choosing the coefficient

The coefficient sets an exchange rate: one nat of KL costs as much as $$\beta$$ units of reward.

-   **Large $$\beta$$**: the policy barely moves from the reference.
-   **Small $$\beta$$**: the policy chases the reward and can drift far.

In practice $$\beta$$ is chosen to hit a KL budget, for example a few nats per response by the end of training. It is either fixed by a sweep or adjusted during training by a controller that raises $$\beta$$ when the measured KL exceeds the target and lowers it otherwise ([Ziegler and others 2019](#ref-ziegler2019)).

<div class="keyidea" markdown="1">

**Key idea**

RL for language models maximizes reward minus $$\beta$$ times the KL from the policy to a frozen reference model. The penalty keeps the policy near text the reference would write, and $$\beta$$ is the exchange rate between reward and drift.

</div>

The penalty is $$\KL(\pit\,\Vert\,\pi_{\text{ref}})$$, with the policy first. KL is not symmetric, and SFT uses it the other way around. The next page explains why the order matters.

## References

Yu, Qiying, and others. 2025. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." *arXiv Preprint arXiv:2503.14476*.
{: #ref-yu2025dapo .csl-entry}

Ziegler, Daniel M., and others. 2019. "Fine-Tuning Language Models from Human Preferences." *arXiv Preprint arXiv:1909.08593*.
{: #ref-ziegler2019 .csl-entry}
