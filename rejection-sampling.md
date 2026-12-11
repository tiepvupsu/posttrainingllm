---
layout: "section"
lang: "en"
title: "Rejection sampling and expert iteration"
slug: "rejection-sampling"
permalink: "/rejection-sampling"
---

SFT is capped by its demonstrations. The simplest way past that cap needs one extra ingredient: a *checker* that can tell a good response from a bad one. It can be a set of unit tests, a math answer key, or a model trained to score responses. Given a checker, nobody has to write good responses out: the model attempts the task and keeps what works.

## The loop

*Rejection-sampling fine-tuning* repeats four steps:

1.  **Sample.** For each prompt $$s_0$$, draw $$N$$ responses (say $$N=8$$) from the *current* model $$\pit$$.

2.  **Check.** Score each response with the checker.

3.  **Keep.** Keep the good ones: every response that passes, or only the highest-scoring one per prompt.

4.  **Fine-tune.** Run ordinary SFT ([the SFT loss](sft#eq:sft)) on the kept responses. Then go back to step 1 with the improved model.

The idea appears under many names. *Best-of-$$N$$ fine-tuning* keeps the best sample per prompt, as in Llama 2 and 3 ([Touvron and others 2023](#ref-touvron2023); [Dubey and others 2024](#ref-dubey2024)). RAFT ([Dong and others 2023](#ref-dong2023)) and ReST ([Gulcehre and others 2023](#ref-gulcehre2023)) are variants for general scores, and STaR ([Zelikman and others 2022](#ref-zelikman2022)) applies it to reasoning: it keeps the chains of thought that reach the correct final answer.

<div class="example" markdown="1">

**Example: one round on the running example**

The SFT model answers the discount prompt correctly half the time: $$\pit=(0.5,0.3,0.2)$$ for A, B, C. We sample $$8$$ answers and get about $$4$$ A's, $$2$$ B's and $$2$$ C's. The answer key keeps the A's. SFT on those raises $$\pit(A)$$, say to $$0.6$$, so the next round yields about $$5$$ correct answers out of $$8$$. Each round's training data is better than the last, because it is drawn from a better model and filtered by the same checker. Nothing caps this at the demonstrators' accuracy.

</div>

## Expert iteration

The general pattern behind this loop is *expert iteration* ([Anthony, Tian, and Barber 2017](#ref-anthony2017)), which came from game-playing AI. It alternates two roles:

1.  **Expert.** Spend extra computation to find better answers than the model would give on its own.

2.  **Apprentice.** Train the model to imitate the expert's answers.

Each round, the expert starts from a stronger apprentice, so it finds even better answers. AlphaGo Zero ([Silver and others 2017](#ref-silver2017)) works this way: a tree search guided by the network plays stronger moves than the network alone, and the network is trained to predict the search's moves. For language models the expert is much simpler: sample $$N$$ times and let the checker pick.

## Why it beats SFT

-   **The data can be better than any demonstration.** SFT copies a fixed set of responses. Here the checker decides what counts as good, so the training set improves as the model improves. A checker can recognize a correct answer even when nobody wrote it out. In [the toy experiment on the SFT page](sft#fig:landscape-toy), SFT stops at the demonstrators' $$56\%$$, while this loop reaches $$90\%$$.

-   **The data comes from the model itself.** The model practices on the responses it actually produces, including the prefixes it will actually be in at test time. That removes the train–test mismatch behind [exposure bias](sft#exposure-bias).

## In practice

-   **How many samples.** $$N$$ between $$4$$ and $$64$$ is typical. A prompt with pass rate $$p$$ yields at least one success with probability $$1-(1-p)^N$$, so larger $$N$$ helps on hard prompts, at a proportional cost in generation.

-   **Temperature.** Samples must differ to be worth checking, so they are drawn at temperature $$1$$ ([Sampling responses for training](generation)). Near-greedy samples are near-copies.

-   **Which samples to keep.** With a pass/fail checker, keep every passing sample, or at most a few per prompt so that easy prompts do not flood the dataset. With a graded score, keep the best sample per prompt.

-   **Clean-up.** Remove near-duplicates and spot-check the kept samples: anything the checker wrongly accepts becomes training data.

-   **Rounds.** Each round samples from the latest model. Gains usually shrink after a few rounds, as the remaining prompts are those the model almost never solves.

<div class="keyidea" markdown="1">

**Key idea**

Rejection sampling is SFT on the model's own responses that pass a checker. The checker, not a demonstrator, sets the quality bar, so the model can improve past its demonstrations.

</div>

**The vanilla method.** Sample $$N$$ responses per prompt at temperature $$1$$, keep those that pass, fine-tune on them with the SFT loss, repeat.

**Its limits.** It throws away every failed sample, learns nothing from a prompt where all samples fail, and is only as good as its checker. To see exactly what it optimizes, and what it misses, we need a tool from reinforcement learning: the policy gradient. The next page first states the setting precisely.

## References

Anthony, Thomas, Zheng Tian, and David Barber. 2017. "Thinking Fast and Slow with Deep Learning and Tree Search." In *Advances in Neural Information Processing Systems*.
{: #ref-anthony2017 .csl-entry}

Dong, Hanze, and others. 2023. "RAFT: Reward Ranked Finetuning for Generative Foundation Model Alignment." *Transactions on Machine Learning Research*.
{: #ref-dong2023 .csl-entry}

Dubey, Abhimanyu, and others. 2024. "The Llama 3 Herd of Models." *arXiv Preprint arXiv:2407.21783*.
{: #ref-dubey2024 .csl-entry}

Gulcehre, Caglar, and others. 2023. "Reinforced Self-Training (ReST) for Language Modeling." *arXiv Preprint arXiv:2308.08998*.
{: #ref-gulcehre2023 .csl-entry}

Silver, David, and others. 2017. "Mastering the Game of Go Without Human Knowledge." *Nature* 550: 354–59.
{: #ref-silver2017 .csl-entry}

Touvron, Hugo, and others. 2023. "Llama 2: Open Foundation and Fine-Tuned Chat Models." *arXiv Preprint arXiv:2307.09288*.
{: #ref-touvron2023 .csl-entry}

Zelikman, Eric, Yuhuai Wu, Jesse Mu, and Noah Goodman. 2022. "STaR: Bootstrapping Reasoning with Reasoning." In *Advances in Neural Information Processing Systems*.
{: #ref-zelikman2022 .csl-entry}
