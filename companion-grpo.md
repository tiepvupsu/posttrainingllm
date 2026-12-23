---
layout: "section"
lang: "en"
title: "GRPO and its relatives"
slug: "companion-grpo"
permalink: "/companion-grpo"
---

RL with verifiable rewards and a group baseline, and the variants that each fix one of its biases.

## RLVR with GRPO

**Idea.** Sample a group of answers per prompt, grade each with a program, and push up those better than their siblings.

**Key equation.**

$$
\hat A_i=\frac{R_i-\operatorname{mean}(R_1,\dots,R_G)}{\operatorname{std}(R_1,\dots,R_G)} \label{eq:grpo-adv}
$$

$$
\mathcal L=-\frac1G\sum_{i=1}^G\frac1{\vert\bm a_i\vert}\sum_t\Big[\min\big(\rho_{i,t}\hat A_i,\,\mathrm{clip}(\rho_{i,t})\,\hat A_i\big)-\beta\,k_{3,i,t}\Big] \label{eq:grpo-loss}
$$

Here $$\rho_{i,t}$$ is token $$t$$'s probability ratio between the current and the sampling policy, clipped to $$[1-\epsilon,1+\epsilon]$$.

<div class="llmlink" markdown="1">

**In words**

The reward $$R_i$$ comes from a verifier: an answer check or unit tests ("RL with verifiable rewards"). The baseline is the group's own average, so "good" means "better than the model's other answers to this same prompt", and the division by the group's spread puts every prompt on the same scale. Every token of response $$i$$ gets the same advantage $$\hat A_i$$. [The clipped ratio](companion-ideas#reusing-a-batch-the-importance-ratio-and-the-clip) lets the batch be reused for a few steps, and the KL is a separate $$k_3$$ term in the loss rather than part of the reward. There is no critic and no reward model.

</div>

**Pros**

-   Light: the policy and the reference only, about half the memory of PPO-RLHF.
-   A per-prompt baseline without training anything.
-   Verifiable rewards are much harder to hack than a learned reward model.
-   The method behind today's reasoning models (DeepSeekMath, DeepSeek-R1).

**Cons**

-   Only for tasks that a program can check.
-   A group with all-equal rewards has zero advantage: at pass rate $$0.02$$ and $$G=8$$, $$85\%$$ of groups teach nothing.
-   Dividing by the standard deviation reweights prompts toward the very easy and the very hard: the objective becomes $$\sum_{s_0}2\arcsin\sqrt{p(s_0)}$$ instead of the pass rate $$\sum_{s_0}p(s_0)$$.
-   Dividing by the length makes long wrong answers cheap, so responses grow.
-   Costs $$G$$ samples per prompt.

**Use it when** the task is math, code, or anything with a checker, and the model already solves it sometimes.

**Typical failures**

-   Verifier false positives (a lenient parser, weak tests) become reward hacking. Measure the verifier first.
-   Format rewards that dominate the correctness reward.
-   Length blows up and hits the limit. Log the length of correct and wrong answers separately, and the truncation rate.
-   Entropy collapse. After a collapse onto wrong answers, all-wrong groups give no gradient to climb back.

In the book: [Verifiable rewards](rlvr), [GRPO: a baseline from a group of samples](grpo), [When GRPO struggles](grpo-limits), [Reasoning models and the limits of the loop](rlvr-limits), [PPO-RLHF and GRPO](ppo-llm).

## GRPO's relatives

**Idea.** Each variant changes one piece of GRPO to fix one of its biases or instabilities.

**Key equation (RLOO).**

$$
\hat A_i=R_i-\frac1{G-1}\sum_{j\ne i}R_j \label{eq:rloo}
$$

<div class="llmlink" markdown="1">

**In words**

Compare each answer with the average of the *other* answers to the same prompt. Because the baseline does not include the answer itself, the estimate is unbiased for the plain pass rate, and with no division by the standard deviation there is no reweighting of prompts.

</div>

| method | what it changes, and why |
|:--|:--|
| RLOO | Leave-one-out baseline, one step per batch: REINFORCE done right. Unbiased. |
| Dr. GRPO | Removes the division by the standard deviation and by length: the plain policy gradient with a group baseline. No prompt reweighting, no cheap long wrong answers. |
| DAPO | Raises the upper clip ($$\epsilon_{\text{high}}=0.28$$) so rare tokens can grow; keeps only groups with mixed rewards; averages per token; filters or penalizes overlong answers; drops the KL. |
| GSPO | One length-normalized ratio per response instead of per token, matching the response-level reward. More stable, especially for mixture-of-experts models. |
| REINFORCE++ | Keeps PPO's clip, no critic, normalizes advantages over the whole batch. |

**Use it when** GRPO trains but shows the symptom a variant targets: entropy collapse (DAPO's clip-higher), growing length (Dr. GRPO), instability with large or sparse models (GSPO).

**Watch for** differences between variants that are within seed noise. Compare them like an A/B test: a fixed budget, several seeds, paired evaluation, and a correction for testing many variants.

In the book: [Three group baselines](grpo#three-group-baselines), and [When GRPO struggles](grpo-limits) for Dr. GRPO and DAPO. The rest of GRPO's design space is covered in a later chapter of the book that is not yet on this site.
