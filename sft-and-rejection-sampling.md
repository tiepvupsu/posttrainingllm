---
layout: "section"
lang: "en"
title: "Supervised Fine-Tuning and Rejection Sampling"
slug: "sft-and-rejection-sampling"
permalink: "/sft-and-rejection-sampling"
---

[Before You Start](intro) explained what a pretrained model is, how it writes a response one token at a time, and why it needs post-training. This chapter covers the two simplest ways to do that training.

The first is to show the model good responses and have it imitate them. This works well as a baseline, but the model ends up only about as good as whoever wrote the responses. To go further, it has to learn from its own: the model attempts a task many times, and we train it on the attempts that succeed. Both methods use the same loss; only the training datasets are generated differently.

Before the methods themselves, we need to know what post-training can learn from.

## Three kinds of signal

Post-training learns from three kinds of signal. Every method in Part I uses one or more of them:

-   **Demonstrations**: examples of a good response $$\bm a$$ to a prompt $$s_0$$, written by a human or by a stronger model.

-   **Comparisons**: judgments that response $$\bm a_w$$ is better than response $$\bm a_l$$ for the same prompt.

-   **Rewards**: a score $$R(s_0,\bm a)$$ from a learned model, a rubric, a unit test or an answer checker.

<div class="example" markdown="1">

**Example: the three signals on the running example**

Our [running example](next-token#running-example) is the discount prompt: “A shirt costs $20 after a 20% discount. What was the original price?” Its three possible answers are A ($25, correct), B ($24, confident but wrong) and C ($16, wrong). A *demonstration* is an annotator writing out an answer, ideally A. A *comparison* is an annotator saying “A is better than B.” A *reward* is an answer key returning $$R=(1,0,0)$$ for (A, B, C).

</div>

This chapter uses two of the three; methods that learn from comparisons are discussed in a later chapter. Rejection sampling uses a reward to choose which of the model’s own responses to train on. [Supervised fine-tuning](sft), the next page, needs only demonstrations, so we start there.
