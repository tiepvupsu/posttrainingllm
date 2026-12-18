---
layout: "section"
lang: "en"
title: "AI feedback, distillation and best-of-N"
slug: "companion-other"
permalink: "/companion-other"
---

Three ways around the cost of the methods before: a model labels instead of people, a strong model teaches a small one, or compute is spent at answer time instead of training time.

## AI feedback: RLAIF and Constitutional AI

**Idea.** Replace the human labeler with a model: it compares responses, or critiques and revises them against a written set of principles.

**Key equation.** The losses of RLHF or DPO, with the label replaced by the judge's probability $$P_{\text{judge}}(\bm a_1\succ\bm a_2\given s_0)$$, often a soft label in $$[0,1]$$.

<div class="llmlink" markdown="1">

**In words**

Nothing in the training changes; only where the preference comes from. Constitutional AI adds a supervised phase in which the model critiques its own answer against a principle and rewrites it, and the rewrites become SFT data.

</div>

**Pros**

-   Labels are cheap, fast and consistent; they scale to millions.
-   A written constitution makes the values explicit and easy to change.

**Cons**

-   Inherits the judge's biases: position, length, its own style, confident tone over correctness.
-   RL finds and amplifies those biases. On the running example, a judge that prefers the confident wrong answer B to A $$60\%$$ of the time leaves accuracy at $$0.51$$.

**Use it when** human labels are too costly, especially for harmlessness and style, after checking the judge against human labels.

**Typical failures**

-   Position bias: swap the order of the two responses and check that the verdict holds. Control for length.
-   Measure the judge's agreement with humans on the policy's own outputs, not only on a benchmark.

In the book: [AI feedback: RLAIF and Constitutional AI](ai-feedback).

## Distillation

**Idea.** Train a small student to imitate a strong teacher $$\pi_T$$.

**Key equations.** Three versions:

-   **sequence-level:** SFT on responses $$\bm a\sim\pi_T(\cdot\given s_0)$$;
-   **logit-level:** $$\min_\theta\E\sum_t\KL\big(\pi_T(\cdot\given s_t)\,\|\,\pit(\cdot\given s_t)\big)$$;
-   **on-policy:** sample $$\bm a\sim\pit$$, then $$\min_\theta\sum_t\KL\big(\pit(\cdot\given s_t)\,\|\,\pi_T(\cdot\given s_t)\big)$$.

<div class="llmlink" markdown="1">

**In words**

Sequence-level: the teacher writes the demonstrations. Logit-level: at every position, match the teacher's whole distribution over the next token, which carries far more information than one sampled token. On-policy: the student writes, and the teacher grades each of the student's tokens, which removes exposure bias.

</div>

**Pros**

-   The cheapest way to transfer capability, including behavior the teacher learned by RL.
-   Logit-level gives a dense signal on every token.

**Cons**

-   Capped by the teacher.
-   Logit-level needs the teacher's probabilities and the same tokenizer.
-   The off-policy versions keep SFT's exposure bias.

**Use it when** you need a small, fast model and have a stronger one. On the running example the student reaches about the teacher's $$0.95$$.

**Typical failure.** A student too small to represent the teacher's behavior learns its style but not its skill.

In the book: [Distillation: copying a strong model](distillation).

## Best-of-N: spending compute at inference

**Idea.** Sample $$N$$ answers and return the one a scorer likes best, or the majority answer. No training.

**Key equation.**

$$
\bm a^\star=\argmax_{i\le N}\ \mathrm{score}(\bm a_i),\quad\bm a_i\sim\pit,\qquad
P(\text{a correct answer is among them})=1-(1-p)^N \label{eq:bon}
$$

<div class="llmlink" markdown="1">

**In words**

If one sample is right with probability $$p$$, at least one of $$N$$ independent samples is right with probability $$1-(1-p)^N$$, and a perfect checker then finds it. On the running example, $$p=0.5$$ and $$N=4$$ give $$1-0.5^4\approx0.94$$. Best-of-N also moves the output distribution only a little: its KL from the base model is at most $$\log N-(N-1)/N$$.

</div>

**Pros**

-   No training; works on top of any model.
-   A strong baseline that any trained method should beat.

**Cons**

-   $$N$$ times the inference cost, on every query.
-   With a noisy reward model, the winner is often the one the scorer overrates (the winner's curse).
-   Majority voting fails when the most common answer is wrong.

**Use it when** there is no training budget, queries are rare, or latency does not matter. Also as an evaluation yardstick.

In the book: [Best-of-N: spending compute when answering](best-of-n), [Putting it together](recipes).
