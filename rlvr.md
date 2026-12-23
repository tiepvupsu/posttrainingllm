---
layout: "section"
lang: "en"
title: "Verifiable rewards"
slug: "rlvr"
permalink: "/rlvr"
---

[The basic RL loop](basic-loop) works with any reward. This page plugs in the reward that made today's reasoning models: a program that checks the answer. Using a program's verdict as the reward is called *RL with verifiable rewards* (RLVR), a name popularized by Tülu 3 ([Lambert and others 2024](#ref-lambert2024)).

## What changes compared with rejection sampling

[Rejection sampling](rejection-sampling) uses the same kind of checker. RLVR differs in three ways:

-   **Wrong answers get negative weight.** With a baseline, an answer that does worse than the prompt's average is pushed *down* instead of being thrown away ([Rejection sampling is a policy gradient](rs-policy-gradient)).
-   **Updates are on-policy.** The model samples, takes a gradient step, and samples again from the updated model, instead of collecting a large batch and fine-tuning on it for a while.
-   **The policy is kept near where it started**, by the KL penalty and, in practice, by limiting the size of each step.

<div class="example" markdown="1">

**Example: the same eight samples, two ways**

A prompt gets $$8$$ sampled answers, and the checker accepts $$2$$ of them: rewards $$(1,1,0,0,0,0,0,0)$$.

-   **Rejection sampling** trains on the two correct answers with weight $$1$$ and ignores the other six: weights $$(1,1,0,0,0,0,0,0)$$.
-   **With a baseline** equal to the mean reward $$0.25$$: weights $$(+0.75,+0.75,-0.25,\dots,-0.25)$$. The six wrong answers are now pushed down.

</div>

## What a verifier looks like

A *verifier* is an ordinary program that maps a prompt and a response to a number, usually $$0$$ or $$1$$:

-   **Answer match.** For math, extract the final answer from the response (for example the content of `\boxed{...}` or the last number), normalize it, and compare it with the reference answer.
-   **Unit tests.** For code, run the generated program on test cases. The reward is $$1$$ if all tests pass, or the fraction that pass.
-   **Format checks.** Small extra rewards for following a required format, such as putting the reasoning between `<think>` tags and the answer after them.

<div class="example" markdown="1">

**Example: a verifier for the discount prompt**

Reference answer: $$25$$. The verifier finds the first dollar amount in the response, removes "$" and a trailing ".00", and compares it with $$25$$.

| response | reward | note |
|:--|:--:|:--|
| "$25, since 20/0.8 = 25." | $$1$$ | answer A |
| "The original price was $25.00." | $$1$$ | normalization handles ".00" |
| "$24. Add 20% back..." | $$0$$ | answer B |
| "Either $24 or $25." | $$0$$ | the first amount is 24 |

The last row is a loophole in miniature. A lenient verifier that accepts a response if the right number appears *anywhere* would give it $$1$$, so it would reward listing several guesses, and RL would learn to do exactly that.

</div>

{% include practice.html notebook="grpo" exercise="1" functions="verify" %}

## Why verifiable rewards matter

Verifiable rewards are much harder to hack than a reward learned from human judgments, because there is no model error to exploit: the answer is right or it is not. They are not impossible to hack (a lenient parser, tests that miss edge cases), so verifiers are written and tested as carefully as any other production code. Because the reward is trustworthy, RL can be run far longer and harder than against a learned reward, and the KL penalty can be small.

<div class="keyidea" markdown="1">

**Key idea**

RLVR is the basic RL loop with a program as the reward: an answer match, unit tests or a format check. A trustworthy reward allows long, aggressive training; a loophole in the program becomes the policy's target.

</div>

**The vanilla method.** The basic loop with a verifier as $$R$$.

**Its limits.** It needs a task with a checkable answer. A pass/fail reward on one sample per prompt is also very noisy, and one baseline for the whole batch mixes easy and hard prompts. The next page fixes the last two by sampling a group of responses per prompt.

## References

Lambert, Nathan, and others. 2024. "Tülu 3: Pushing Frontiers in Open Language Model Post-Training." *arXiv Preprint arXiv:2411.15124*.
{: #ref-lambert2024 .csl-entry}
