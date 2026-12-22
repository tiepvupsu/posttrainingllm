---
layout: "section"
lang: "en"
title: "Supervised Fine-Tuning and Rejection Sampling"
slug: "sft-and-rejection-sampling"
permalink: "/sft-and-rejection-sampling"
---

[Before You Start](intro) explained what a pretrained model is, how it writes a response one token at a time, and why it needs post-training. This chapter starts the training itself, with the two simplest methods.

The most direct way to train is to show the model good responses and have it imitate them. This works well, but the model can then be no better than the people who wrote the responses. To get past that limit, the model has to learn from responses it writes itself: it attempts a task many times, and we train it on the attempts that succeed. Both methods use the same loss. Only the author of the responses changes.

The running example is still the [discount prompt](next-token#running-example): “A shirt costs $20 after a 20% discount. What was the original price?” It has three possible answers, A ($25, correct), B ($24, confident but wrong) and C ($16, wrong). Every method in Part I is run on it, with numbers small enough to check by hand.

Before the first method, we need to know what post-training is trying to achieve and what it can learn from.

## What post-training is for

Post-training changes which continuations a pretrained model prefers, while keeping what pretraining taught it ([Before You Start](intro#post-training-makes-it-useful)). Its goals, roughly in the order the field took them on, are:

1.  **Instruction following and format**: answer the question, in the requested format, as an assistant rather than a document.

2.  **Helpfulness and harmlessness**: prefer answers people judge better, and refuse genuinely harmful requests.

3.  **Reasoning**: solve multi-step problems correctly, often by thinking at length before answering.

4.  **Agency**: use tools, browse, write and run code, across many turns.

## Three kinds of signal

To reach these goals, post-training can learn from three kinds of signal, and every method in Part I is a way of using one or more of them:

-   **Demonstrations**: examples of good responses $$(s_0,\bm a)$$, written by people or by a stronger model.

-   **Comparisons**: judgments that response $$\bm a_w$$ is better than $$\bm a_l$$ for prompt $$s_0$$.

-   **Rewards**: a score $$R(s_0,\bm a)$$, from a learned model, a rubric, a unit test or an answer checker.

<div class="example" markdown="1">

**Example: the three signals on the running example**

Each signal looks different on the discount prompt. A *demonstration* is an annotator writing out one of the three answers. A *comparison* is an annotator saying “A is better than B.” A *reward* is an answer key returning $$R=(1,0,0)$$ for (A, B, C).

</div>

The simplest signal to use is the first one: show the model good responses and train it to produce them. That is [supervised fine-tuning](sft), the next page.
