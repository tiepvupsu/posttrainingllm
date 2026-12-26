---
layout: "section"
lang: "en"
title: "Rejection sampling and expert iteration"
slug: "rejection-sampling"
permalink: "/rejection-sampling"
---

[SFT](sft) is [capped by its demonstrations](sft#what-sft-learns-the-demonstrator). The simplest way past that cap needs one extra ingredient: a *checker* that can tell a good response from a bad one. It can be a set of unit tests, a math answer key, or a model trained to score responses. With a checker, nobody has to write good responses: the model attempts the task and keeps what works.

## The loop

*Rejection-sampling fine-tuning* repeats four steps:

1.  **Sample.** For each prompt $$s_0$$, draw $$N$$ responses (say $$N=8$$) from the *current* model $$\pit$$.

2.  **Check.** Score each response with the checker.

3.  **Keep.** Keep the good ones: every response that passes or, if the scores are graded, the highest-scoring one per prompt. The rest are rejected, hence the name.

4.  **Fine-tune.** Train on the kept responses with [the SFT loss](sft#eq:sft). Then go back to step 1 with the improved model.

<div class="example" markdown="1">

**Example: one round on the running example**

The SFT model answers the discount prompt correctly half the time: $$\pit=(0.5,0.3,0.2)$$ for A, B, C. We sample $$8$$ answers and get about $$4$$ A's, $$2$$ B's and $$2$$ C's. The answer key keeps the A's. A few SFT updates on those raise $$\pit(A)$$, say to $$0.6$$, so the next round yields about $$5$$ correct answers out of $$8$$.

</div>

{% include practice.html notebook="rejection_sampling" exercise="3" functions="keep_passing" %}

The idea appears under many names. *Best-of-$$N$$ fine-tuning* keeps the best sample per prompt, as in Llama 2 and 3 ([Touvron and others 2023](#ref-touvron2023); [Dubey and others 2024](#ref-dubey2024)). RAFT ([Dong and others 2023](#ref-dong2023)) and ReST ([Gulcehre and others 2023](#ref-gulcehre2023)) are variants for general scores, and STaR ([Zelikman and others 2022](#ref-zelikman2022)) applies it to reasoning: it keeps the chains of thought that reach the correct final answer.

## Expert iteration

The general pattern behind this loop is *expert iteration* ([Anthony, Tian, and Barber 2017](#ref-anthony2017)), which came from game-playing AI. It alternates two roles:

1.  **Expert.** Spend extra computation to find better answers than the model gives in a single attempt.

2.  **Apprentice.** Train the model to imitate the expert's answers.

Each round, the expert starts from a stronger apprentice, so it finds even better answers. AlphaGo Zero ([Silver and others 2017](#ref-silver2017)) works this way: a tree search guided by the network plays stronger moves than the network alone, and the network is trained to predict the search's moves. For language models the expert is much simpler: sample $$N$$ times and let the checker pick.

## Why it beats SFT

-   **The data can be better than the demonstrations.** SFT copies a fixed set of responses. Here the checker decides what counts as good, and the training set improves as the model improves. In [the toy experiment on the SFT page](sft#fig:sft-saturation), SFT stops at the demonstrators' $$56\%$$. Starting from that SFT model, $$200$$ updates of this loop raise the pass rate to $$90\%$$.

-   **The data comes from the model itself.** The model trains on prefixes it wrote itself, like those it will continue at test time. That reduces the train–test mismatch behind [exposure bias](sft#exposure-bias).

## Sample at temperature 1

Step 1 draws the responses by [plain sampling](sampling#autoregressive-sampling): temperature $$1$$, no top-$$k$$ or top-$$p$$. There are two reasons:

-   **Variety.** Greedy decoding writes the same response every time, and a low temperature writes near-copies. If one fails, they all tend to fail, and there is nothing to keep.

-   **Only the checker changes the model.** SFT pulls the model toward the distribution its data came from. Plain samples come from $$\pit$$ itself, so fine-tuning on all of them would, on average, change nothing: any change comes from the checker's choice. Samples drawn at a lower temperature come from a sharper distribution. Fine-tuning on them makes the model less varied round after round, whether or not its answers are right.

## Responses cut off at the length limit

Generation stops at a maximum token length, so a long response can be cut off before its end-of-sequence token. Drop such a response in step 3, even if the checker accepts it: it never shows the model where to stop, and a model trained on many such examples learns not to stop. The same holds for a demonstration in SFT that was cut to fit the context window.

Dropping has a side effect: if the limit is tight, long correct solutions are lost and the kept set leans toward short ones. Track the fraction of responses that are cut off, and raise the limit if it is high.

## In practice

-   **How many samples.** $$N$$ between $$4$$ and $$64$$ is typical. A prompt with pass rate $$p$$ yields at least one success with probability $$1-(1-p)^N$$, so a larger $$N$$ helps on hard prompts, at a proportional cost in generation. At $$p=0.1$$, $$N=8$$ finds a success $$57\%$$ of the time and $$N=64$$ almost always.

-   **Which samples to keep.** With a pass/fail checker, cap the number kept per prompt at a few, so that easy prompts do not flood the dataset.

-   **Clean-up.** Remove near-duplicates and spot-check the kept samples: anything the checker wrongly accepts becomes training data.

-   **How many rounds.** Gains usually shrink after a few rounds, because the prompts still unsolved are those the model almost never solves.

{% include practice.html notebook="rejection_sampling" exercise="2" functions="pass_at_k" %}

<div class="keyidea" markdown="1">

**Key idea**

Rejection sampling is SFT on the model's own responses that pass a checker. The checker, not a demonstrator, sets the quality bar, so the model can improve past its demonstrations.

</div>

**The vanilla method.** Sample $$N$$ responses per prompt at temperature $$1$$, keep those that pass, fine-tune on them with the SFT loss, repeat.

**Its limits.** It throws away every failed sample, learns nothing from a prompt where all samples fail, and is only as good as its checker. The next chapter introduces a tool from reinforcement learning, [the policy gradient](policy-gradient-intro), which shows exactly what rejection sampling optimizes and how to learn from the failures too.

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
