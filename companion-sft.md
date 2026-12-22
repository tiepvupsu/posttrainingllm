---
layout: "section"
lang: "en"
title: "SFT and rejection sampling"
slug: "companion-sft"
permalink: "/companion-sft"
---

Two ways to train with the plain SFT loss: on demonstrations written by others, and on the model's own answers that a checker accepts.

## Supervised fine-tuning (SFT)

**Idea.** Show the model good responses and make them more likely, token by token.

**Key equation.** The loss is computed on response tokens only:

$$
\mathcal L_{\text{SFT}}(\theta)=-\E_{(s_0,\bm a^\star)\sim\mathcal D}\Big[\sum_t\log\pit(a^\star_t\given s_t)\Big] \label{eq:sft}
$$

<div class="llmlink" markdown="1">

**In words**

For each demonstration, look at every token the demonstrator wrote and increase its probability given the prompt and the demonstrator's tokens before it. The prompt tokens are masked out: the model should learn to answer, not to write prompts. Minimizing this is the same as minimizing the forward KL from the demonstrator to the model, which punishes the model wherever the demonstrator puts probability and the model does not. So SFT copies *everything* in the data, good and bad.

</div>

**Pros**

-   Simple, stable and cheap: one forward and backward pass per example, no sampling.
-   Fixes the format, the chat template, tool syntax and basic behavior quickly.
-   Every later method starts from an SFT model.

**Cons**

-   Capped by the demonstrator: it converges to the demonstrator, not past it. On the running example half the annotators wrote A, so SFT reaches $$0.50$$.
-   No notion of "better": a confident wrong demonstration (B) is copied as eagerly as a right one.
-   No negative signal: it never sees what not to do.
-   Exposure bias: it trains on perfect prefixes but generates from its own, imperfect ones.

**Use it when** you have good demonstrations. Always as the first stage.

**Typical failures**

-   Loss computed on prompt tokens (a missing mask), or a chat template at inference that differs from training.
-   Overfitting a small set: repetition, forgetting general skills. Use few epochs and watch the held-out loss.
-   Low-quality demonstrations silently lower the ceiling of every stage after.

In the book: [Supervised fine-tuning (SFT)](sft).

## Rejection sampling (expert iteration)

**Idea.** Let the model answer, keep the answers a checker accepts, and fine-tune on those.

**Key equation.** SFT on the accepted samples $$\{\bm a_i\sim\pit(\cdot\given s_0):R(s_0,\bm a_i)=1\}$$, which in gradient form is

$$
\grad J\approx\E\big[\1[R=1]\,\grad\log\pit(\bm a\given s_0)\big] \label{eq:rs}
$$

<div class="llmlink" markdown="1">

**In words**

The model becomes its own demonstrator, filtered by a checker. In gradient form it is the policy gradient with weight $$1$$ for accepted answers, weight $$0$$ for rejected ones, and no baseline. So it can only push successes up; failures are thrown away instead of being pushed down.

</div>

**Pros**

-   Reuses the SFT code; training is offline and robust.
-   Breaks the demonstration ceiling: the model learns from its own correct answers.
-   A standard data engine between stages (Llama 3, DeepSeek-R1).

**Cons**

-   Learns nothing from failures; nothing pushes wrong answers down.
-   No signal on prompts the model never solves; samples wasted on prompts it always solves.
-   Rounds of it tend to narrow diversity.

**Use it when** a checker exists and the model solves the task sometimes. It is the cheap first step before RL.

**Typical failures**

-   A lenient checker accepts right answers with wrong reasoning, and the model imitates the reasoning.
-   Easy prompts dominate the kept data. Cap the kept samples per prompt.

In the book: [Rejection sampling and expert iteration](rejection-sampling), [Rejection sampling is a policy gradient](rs-policy-gradient).
