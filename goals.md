---
layout: "section"
lang: "en"
title: "What post-training is for"
slug: "goals"
permalink: "/goals"
---

A pretrained model continues a prompt $$s_0$$ the way a typical document would ([Introduction](intro)). Post-training changes which continuations it prefers and keeps what pretraining taught it. Its goals, roughly in the order the field took them on:

1.  **Instruction following and format**: answer the question, in the requested format, as an assistant rather than a document.

2.  **Helpfulness and harmlessness**: prefer answers people judge better, and refuse genuinely harmful requests.

3.  **Reasoning**: solve multi-step problems correctly, often by thinking at length before answering.

4.  **Agency**: use tools, browse, write and run code, across many turns.

Three kinds of signal are available to reach these goals, and every method in Part I is a way of using one or more of them:

-   **Demonstrations**: examples of good responses $$(s_0,\bm a)$$, written by people or by a stronger model.

-   **Comparisons**: judgments that response $$\bm a_w$$ is better than $$\bm a_l$$ for prompt $$s_0$$.

-   **Rewards**: a score $$R(s_0,\bm a)$$, from a learned model, a rubric, a unit test or an answer checker.

<div class="example" markdown="1">

**Example: the running example**

Prompt $$s_0$$: *“A shirt costs $20 after a 20% discount. What was the original price?”* Suppose the model can only give one of three answers:

-   **A**: “$25, since $$20/0.8=25$$.” Correct.

-   **B**: “$24. Add 20% back: $$20\times1.2=24$$.” Wrong, but confident and plausible.

-   **C**: “$16, since $$20\times0.8=16$$.” Wrong.

Each signal looks different on this prompt. A *demonstration* is an annotator writing one of these answers. A *comparison* is an annotator saying “A is better than B.” A *reward* is an answer key returning $$R=(1,0,0)$$ for (A, B, C).

**What a policy looks like here.** Because the model can only give these three answers, a policy is just three probabilities that sum to $$1$$, written as a vector $$\big(\pit(A),\pit(B),\pit(C)\big)$$. For example, $$(0.5,0.3,0.2)$$ means: if we ask the model this question many times, it answers A half the time, B $$30\%$$ of the time and C $$20\%$$ of the time. Its accuracy, the probability of the correct answer, is then $$0.5$$. We track this vector through Part I as each method changes it.

**How this relates to a real LLM.** A real model can produce any token sequence, and the probability of a complete response is the product of its token probabilities ([the sequence probability](next-token#eq:seq-prob)). The running example groups all those sequences into three buckets (every way of answering $25, every way of answering $24, every way of answering $16) and keeps only each bucket’s total probability. That turns a distribution over billions of sequences into a distribution over three answers. It is a toy policy, but every formula in Part I (cross-entropy, KL divergence, the policy gradient, DPO) applies to it as it does to the full model, and each computation fits on one line.

</div>

The simplest signal to use is the first one: show the model good responses and train it to produce them.
