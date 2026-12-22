---
layout: "section"
lang: "en"
title: "The policy gradient and the KL loop"
slug: "companion-pg"
permalink: "/companion-pg"
---

The plain policy gradient, and the same gradient on a reward that is charged for drifting from the reference. Everything after this page elaborates these two.

## Policy gradient with a baseline (REINFORCE)

**Idea.** Sample, score, and make each sample more or less likely in proportion to how much it beat a baseline.

**Key equation.**

$$
\grad J\approx\frac1N\sum_{i=1}^{N}\big(R_i-b\big)\,\grad\log\pit(\bm a_i\given s_0) \label{eq:reinforce}
$$

<div class="llmlink" markdown="1">

**In words**

The Monte Carlo version of [the policy gradient](companion-ideas#the-policy-gradient-sft-on-your-own-samples-weighted): average, over $$N$$ sampled responses, the SFT gradient of each, weighted by its reward minus a baseline. With $$b$$ near the mean reward, about half the samples go up and half go down.

</div>

**Pros**

-   Unbiased for any reward, including non-differentiable ones (an answer key, unit tests, a human).
-   Learns from failures as well as successes.
-   No extra network.

**Cons**

-   High variance: it needs many samples or a good baseline.
-   One reward credits every token of the response equally.
-   On-policy: one step per batch, then the batch is stale.
-   Explores only through its own sampling: an answer it never samples gets no gradient.

**Use it when** you want the plain, unbiased method. RLOO ([GRPO's relatives](companion-grpo#grpos-relatives)) is its practical form for LLMs.

**Typical failures**

-   No baseline with all-positive rewards: the model locks onto whatever it sampled early.
-   Too large a step: one noisy sample collapses the policy onto a wrong answer, and the evidence to undo it is gone.
-   Entropy falling to zero: exploration has stopped.

In the book: [The policy gradient](policy-gradient), [Baselines](pg-baselines), [Exploration](exploration), [Many prompts](many-prompts), [REINFORCE](reinforce).

## RL with a KL penalty: the basic loop

**Idea.** The policy gradient on a reward that is charged for drifting away from the reference.

**Key equation.**

$$
R=r(s_0,\bm a)-\beta\sum_t k_{1,t},\qquad A=R-b,\qquad \theta\leftarrow\theta+\eta\,A\,\grad\log\pit(\bm a\given s_0) \label{eq:basic-loop}
$$

<div class="llmlink" markdown="1">

**In words**

Score the response, subtract $$\beta$$ times its log-probability ratio to the reference (summed over tokens), subtract a baseline, take one policy-gradient step, and sample a fresh batch. The fixed point of this loop is the closed form $$\pi^\star\propto\pi_{\text{ref}}e^{r/\beta}$$ of [the KL penalty](companion-ideas#the-kl-penalty-and-where-it-leads), so you know in advance where training should end.

</div>

**Pros**

-   A known target, and a single dial ($$\beta$$) for how far to go.
-   Keeps fluency and general skills; slows reward hacking.
-   The skeleton that PPO-RLHF and GRPO elaborate.

**Cons**

-   $$\beta$$ must be tuned; the right value depends on the reward's scale.
-   The KL estimate is noisy, especially for long responses.
-   Mode-seeking: diversity drops (pass@$$k$$ at large $$k$$ can fall).
-   Cannot reach answers the reference never produces.

**Use it when** you fine-tune any pretrained model with RL. On the running example with the answer key, accuracy goes from $$0.50$$ to $$0.73$$ at $$\beta=1$$, or to $$0.95$$ at $$\beta=1/3$$.

**Typical failures**

-   $$\beta$$ too small: the reward rises while quality falls (hacking, strange text). Too large: nothing moves.
-   $$k_1$$ put in the loss instead of the reward: the KL term then does nothing.

In the book: [The KL-regularized objective](kl-objective), [Estimating the KL from samples](kl-estimators), [The basic RL loop](basic-loop).
