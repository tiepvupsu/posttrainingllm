---
layout: "section"
lang: "en"
title: "Distillation: copying a strong model"
slug: "distillation"
permalink: "/distillation"
---

[RLVR](rlvr) and [RLHF](rlhf) produce strong models, but strong models are usually large, and every RL run is expensive. *Distillation* makes strong behavior cheap: train a smaller *student* model to imitate a strong *teacher*. It is SFT again, with the teacher as the demonstrator. [SFT converges to its demonstrator](sft#prop:sft-ceiling): a limitation when the demonstrators were mediocre, exactly what we want when the demonstrator is the teacher.

## Why distill

-   **Serving cost.** A model several times smaller is several times cheaper and faster to run, on every query. Training is paid once; serving is paid forever.
-   **Small models learn better from a teacher than from RL.** RL can only reinforce what the policy already samples sometimes ([exploration](exploration#why-the-policy-gradient-carries-over)), and a small model samples good reasoning less often. The DeepSeek-R1 report found that small models trained on R1's reasoning traces outperformed the same small models trained with large-scale RL directly ([DeepSeek-AI 2025](#ref-deepseek2025)).
-   **Better data than people write.** A teacher can produce millions of consistent, step-by-step responses.

There are three ways to imitate a teacher. They differ in what the student sees from the teacher, and in who writes the text.

## Sequence-level distillation: SFT on the teacher's answers

Generate responses to many prompts with the teacher, then run ordinary SFT on them ([Kim and Rush 2016](#ref-kim2016)). The student needs only the teacher's text, not its internals. When a checker exists, the teacher's responses can be filtered first, keeping only correct ones: that is [rejection sampling](rejection-sampling) with the teacher as the sampler.

<div class="example" markdown="1">

**Example: distilling the discount prompt**

After RLVR the teacher answers with $$(0.953,\ 0.028,\ 0.019)$$ ([the closed-form optimum](kl-optimum#the-running-example) at $$\beta=1/3$$). A small student trained by SFT on the teacher's answers converges to the same distribution: accuracy $$0.95$$, with no answer key and no RL. The same student trained on the original demonstrators would stop at $$0.50$$. If the teacher's answers are filtered by the answer key first, the student is trained only on A and can exceed the teacher.

</div>

The right panel of [the figure below](#fig:landscape-bon) shows the same effect in a toy experiment: a fresh student trained by SFT on the RL policy's samples reaches $$0.88$$, far above the $$0.56$$ it gets from the original demonstrations, at a fraction of the RL compute.

<figure id="fig:landscape-bon" markdown="1">

![Figure]({{ '/assets/figures/landscape-bon-distill.png' | relative_url }})

<figcaption markdown="span">Left: best-of-$$N$$ with a perfect verifier, for the SFT and RL policies of the toy experiment ([Best-of-$$N$$](best-of-n)). Right: distillation, a fresh model trained by SFT on samples from the RL policy.</figcaption>
</figure>

## Logit distillation: matching the full distribution

A sampled response shows the student one token at each position. The teacher has a whole probability distribution there, which says how plausible every alternative is. *Logit distillation* ([Hinton, Vinyals, and Dean 2015](#ref-hinton2015)) trains the student to match that distribution:

$$
\min_\theta\ \E\Big[\sum_t\KL\big(\pi_{\text{teacher}}(\cdot\given s_t)\,\Vert\,\pit(\cdot\given s_t)\big)\Big]. \label{eq:logit-distill}
$$

The gradient on the student's logits at one position is $$\pit(\cdot\given s_t)-\pi_{\text{teacher}}(\cdot\given s_t)$$: the same "prediction minus target" as [the SFT gradient](sft#eq:ce-grad), with the teacher's distribution in place of a one-hot target.

<div class="example" markdown="1">

**Example: one token, two kinds of target**

At the first position of the answer, the teacher gives the tokens ("$", "The", "25") the probabilities $$(0.7,\ 0.2,\ 0.1)$$, and the student gives $$(0.5,\ 0.3,\ 0.2)$$.

-   **Sequence-level** (the teacher happened to sample "$"): the target is one-hot $$(1,0,0)$$, the loss is $$-\log0.5=0.69$$, and the gradient on the logits is $$(-0.5,\ 0.3,\ 0.2)$$.
-   **Logit distillation**: the target is $$(0.7,0.2,0.1)$$, the loss is the KL, $$0.085$$, and the gradient is $$(-0.2,\ 0.1,\ 0.1)$$.

The one-hot target says "\$ is right"; the full distribution also says that "The" is a reasonable second choice. That extra information is why logit distillation needs fewer examples. It requires the teacher's probabilities and the same tokenizer (or a mapping between vocabularies).

</div>

## On-policy distillation: the student writes

Both methods above train the student on the *teacher's* text, so the student has the same train–test mismatch as SFT: at test time it continues its own text, which may drift into prefixes the teacher never wrote ([exposure bias](sft#exposure-bias)). *On-policy distillation* ([Agarwal and others 2024](#ref-agarwal2024)) lets the student write, and asks the teacher to score every token the student wrote. With the reverse KL as the objective,

$$
\min_\theta\ \E_{\bm a\sim\pit}\Big[\sum_t\log\frac{\pit(a_t\given s_t)}{\pi_{\text{teacher}}(a_t\given s_t)}\Big],
$$

which is RL with a reward on every token:

$$
r_t=\log\pi_{\text{teacher}}(a_t\given s_t)-\log\pit(a_t\given s_t).
$$

This is exactly the [KL-shaped reward](basic-loop#eq:shaped-reward) with the teacher in place of the reference and no other reward. The student learns what to do in the situations it actually creates, and, being reverse KL, it is [mode-seeking](forward-reverse-kl): it concentrates on the teacher's most likely behaviors.

| | sequence-level | logit | on-policy |
|:--|:--|:--|:--|
| who writes the text | teacher | teacher | student |
| signal per token | one sampled token | full distribution | teacher's log-probability of the student's token |
| needs teacher's probabilities | no | yes | yes |
| exposure bias | yes | yes | no |

<div class="keyidea" markdown="1">

**Key idea**

Distillation is SFT with a strong model as the demonstrator. Matching the teacher's full distribution gives more signal per token, and letting the student write removes exposure bias.

</div>

**The vanilla method.** Sample responses from the teacher, filter them with a checker if one exists, and fine-tune the student on them with the SFT loss.

**Its limits.** It transfers capability; it does not create it: the student is bounded by the teacher unless a checker filters the teacher's outputs. A much smaller student cannot absorb everything, unfiltered teacher errors are copied, and some model licenses restrict training on a model's outputs. Distillation spends compute once to make every later answer cheap. The next page makes the opposite trade.

## References

Agarwal, Rishabh, and others. 2024. "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes." In *International Conference on Learning Representations*.
{: #ref-agarwal2024 .csl-entry}

DeepSeek-AI. 2025. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning." *arXiv Preprint arXiv:2501.12948*.
{: #ref-deepseek2025 .csl-entry}

Hinton, Geoffrey, Oriol Vinyals, and Jeff Dean. 2015. "Distilling the Knowledge in a Neural Network." *arXiv Preprint arXiv:1503.02531*.
{: #ref-hinton2015 .csl-entry}

Kim, Yoon, and Alexander M. Rush. 2016. "Sequence-Level Knowledge Distillation." In *Proceedings of EMNLP*.
{: #ref-kim2016 .csl-entry}
