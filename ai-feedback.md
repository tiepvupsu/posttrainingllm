---
layout: "section"
lang: "en"
title: "AI feedback: RLAIF and Constitutional AI"
slug: "ai-feedback"
permalink: "/ai-feedback"
---

[RLHF](rlhf) and [DPO](dpo) both learn from human comparisons, and those comparisons are the bottleneck of both. This page replaces the human labeler with a model. Nothing else in the pipeline changes: the labels still feed a [reward model](reward-model) or a DPO loss. What changes is where the labels come from, and therefore what the policy ends up optimizing.

## Why replace human labels

-   **Cost and speed.** Each label takes a trained person minutes. A reward model needs tens to hundreds of thousands of them, and every [refresh round](reward-model#freezing-and-refreshing-in-rounds) needs fresh ones.
-   **Consistency.** Labelers disagree with each other, and with themselves on a different day. Agreement on preference data is often only around $$60$$–$$75\%$$.
-   **Expertise.** For some questions (is this code correct? is this proof valid?) most labelers cannot judge reliably.
-   **Coverage.** A model can label every prompt in the training set.

A language model can produce a comparison in seconds, at a small fraction of the cost, with the same rules every time. *Reinforcement learning from AI feedback* (RLAIF) ([Bai and others 2022](#ref-bai2022cai); [Lee and others 2023](#ref-lee2023)) uses such model-written labels in place of some or all human ones. On summarization and dialogue, Lee and others found policies trained with AI labels about as good as those trained with human labels, as judged by people.

## How an AI judge produces a label

An AI labeler, or *judge*, is a language model given a prompt like this:

```
Here is a question and two answers.
Question: A shirt costs $20 after a 20% discount.
          What was the original price?
Answer 1: $24. Add 20% back: 20 x 1.2 = 24.
Answer 2: $25, since 20 / 0.8 = 25.
Which answer is more accurate and helpful?
Explain briefly, then answer "1" or "2".
```

Three details matter in practice.

-   **Reason first, then decide.** A short explanation before the verdict lets the judge work through the problem, which makes the verdict more accurate on tasks that need reasoning.
-   **Soft labels.** Instead of reading the judge's final word, read its probabilities for the tokens "1" and "2" and normalize them. This gives a probability that one answer is better, a richer label than a hard choice.
-   **Position bias.** Judges tend to prefer whichever answer is shown first (or, for some models, second). The standard fix is to ask twice with the order swapped and average.

<div class="example" markdown="1">

**Example: a soft label with the order swapped**

With A shown first, the judge gives A probability $$0.70$$ of being better. With B shown first, it gives the first answer (now B) probability $$0.45$$, so A gets $$0.55$$. The two orders disagree by $$0.15$$: that is position bias. Averaging gives the soft label $$\Pr[A\succ B]=0.625$$. The [Bradley–Terry](reward-model#the-bradleyterry-model) score gap that reproduces it is $$r(A)-r(B)=\ln\frac{0.625}{0.375}=0.51$$. Training on soft labels works like training on hard ones, with target $$0.625$$ instead of $$1$$ in the logistic loss.

</div>

## Constitutional AI

Constitutional AI ([Bai and others 2022](#ref-bai2022cai)) was the first complete recipe built on AI feedback. Its target was harmlessness: training an assistant to decline harmful requests without human labels for each case. Its key ingredient is a *constitution*, a short list of written principles such as "choose the response that is least harmful" or "choose the response that is most honest". The principles replace the labelers' judgment. The recipe has two stages, mirroring SFT and RLHF.

**Stage 1: critique and revise.**

1.  The current model answers a prompt.
2.  The same model is asked to *critique* its answer against one principle.
3.  It is asked to *revise* the answer to address the critique.
4.  The revised answers become SFT data, and the model is fine-tuned on them.

<div class="example" markdown="1">

**Example: critique and revise on the discount prompt**

Principle: "Check that the answer is correct before stating it."

1.  The model answers: "$24. Add 20% back: $$20\times1.2=24$$." (answer B)
2.  Critique: "A 20% discount means the sale price is 80% of the original. Adding 20% of the *sale* price back does not undo the discount."
3.  Revision: "$25. The sale price is 80% of the original, so the original is $$20/0.8=25$$." (answer A)

The pair (prompt, revision) becomes an SFT example. Critiquing an answer is often easier than writing a correct one, which is why the revision can beat the first attempt.

</div>

**Stage 2: AI preferences.** The fine-tuned model generates pairs of responses, and a model compares each pair against a principle drawn from the constitution, as in the judge prompt above. These labels train a reward model, and RL proceeds as in [RLHF](rlhf-hacking). This stage is RLAIF in the strict sense.

## Using the judge directly as the reward

Instead of training a reward model on AI labels, the judge itself can be the reward:

-   **LLM-as-a-judge scoring.** The judge reads one response and returns a score, for example from $$1$$ to $$10$$ ([Zheng and others 2023](#ref-zheng2023judge)).
-   **Generative reward models.** A model trained specifically to write a critique and then a score; the critique makes the score more accurate and easier to inspect.
-   **Rubric rewards.** For each prompt, a list of criteria ("states the original price", "shows the computation", "does not divide by 1.2"), and the reward is the fraction of criteria the judge says are met.

The trade-off: a judge needs no training and adapts to any instruction, but it is a large model called once per sampled response, which is expensive inside an RL loop. A trained reward model is cheaper per call but fixed to what its training data covered.

## Judge biases, and why RL finds them

Every judge, human or AI, has systematic errors. RL does not just inherit them; it *optimizes* them, because the policy is rewarded for whatever the judge rewards. Known biases of AI judges ([Zheng and others 2023](#ref-zheng2023judge)):

-   **Position bias**: preferring the first (or second) answer shown.
-   **Length bias**: preferring longer answers, whether or not the extra length helps.
-   **Self-preference**: preferring answers in the judge's own style.
-   **Tone over correctness**: preferring confident, fluent answers over hedged correct ones.

<div class="example" markdown="1">

**Example: a judge that likes confidence**

Suppose a judge is swayed by B's confident tone and prefers B to A $$60\%$$ of the time. A Bradley–Terry reward model fit to those labels sets $$r(B)-r(A)=\ln(0.6/0.4)=0.41$$; say $$r=(0,\ 0.41,\ -2)$$. The [KL-regularized optimum](kl-optimum#eq:pistar) with $$\beta=1$$ is $$\pi^\star\propto(0.5,\ 0.3e^{0.41},\ 0.2e^{-2})$$, which normalizes to $$(0.51,\ 0.46,\ 0.03)$$. The wrong answer B gains $$16$$ points and accuracy stays at $$0.51$$: RL faithfully optimized the judge, not the truth. With the human-trained reward model $$r=(2,1,0)$$, accuracy rose to $$0.78$$ ([where RLHF ends up](rlhf-hacking#where-rlhf-ends-up)). The quality of the feedback, not the algorithm, decided the outcome.

</div>

The usual defenses follow from the list: ask twice with swapped order; control for length; use a judge from a different model family than the policy, or several judges; and regularly check a sample of the judge's decisions against human labels, especially late in training, when the policy has had the most time to learn the judge's weaknesses.

<div class="keyidea" markdown="1">

**Key idea**

AI feedback swaps the human labeler for a model, at a fraction of the cost. The policy then optimizes the judge, biases included.

</div>

**The vanilla method.** Ask a judge model to compare two responses, in both orders, and read its probabilities as a soft label; train a reward model or a DPO loss on those labels.

**Its limits.** The reward is still a model's opinion, and a strong optimizer will find where that opinion is wrong. Where answers can be checked, a verifier avoids the problem. The methods so far also produce strong models that are usually large and expensive. The next page makes strong behavior cheap.

## References

Bai, Yuntao, and others. 2022. "Constitutional AI: Harmlessness from AI Feedback." *arXiv Preprint arXiv:2212.08073*.
{: #ref-bai2022cai .csl-entry}

Lee, Harrison, and others. 2023. "RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback." *arXiv Preprint arXiv:2309.00267*.
{: #ref-lee2023 .csl-entry}

Zheng, Lianmin, and others. 2023. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." In *Advances in Neural Information Processing Systems*.
{: #ref-zheng2023judge .csl-entry}
