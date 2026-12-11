---
layout: "section"
lang: "en"
title: "Exploration: learning only from what you sample"
slug: "exploration"
permalink: "/exploration"
---

The [policy gradient](policy-gradient) learns only from the answers it samples. This page asks how well that explores, compared with methods that keep a running average per answer, and why the policy gradient is still the method that carries over to language models.

## The race

We start with the result. Five learners face the [noisy running example](bandit#the-setting): answers A, B, C with thumbs-up rates $$\mu=(0.7,0.5,0.2)$$, $$500$$ rounds, averaged over $$2{,}000$$ runs. The gradient bandit ([REINFORCE with a mean baseline](pg-baselines#eq:gradient-bandit)) starts from the SFT policy $$(0.5,0.3,0.2)$$; the others start knowing nothing.

| method | regret | shows of A / B / C | P(A), end |
|:--|:--:|:--:|:--:|
| greedy | $$37.8$$ | $$352$$ / $$121$$ / $$27$$ | $$0.71$$ |
| $$\varepsilon$$-greedy ($$0.1$$) | $$20.5$$ | $$427$$ / $$53$$ / $$20$$ | $$0.92$$ |
| UCB1 | $$31.3$$ | $$385$$ / $$88$$ / $$28$$ | $$0.87$$ |
| Thompson sampling | $$\mathbf{10.8}$$ | $$458$$ / $$34$$ / $$8$$ | $$\mathbf{0.98}$$ |
| gradient bandit | $$16.4$$ | $$444$$ / $$39$$ / $$17$$ | $$0.97$$ |

Regret is [the reward lost to always showing A](bandit#eq:regret); "P(A), end" is the fraction of the last $$50$$ rounds in which A was shown. Each row can be checked against the gaps $$\Delta=(0,0.2,0.5)$$: for Thompson sampling, $$34(0.2)+8(0.5)=10.8$$. The rest of this page explains the rows.

## Greedy: exploiting too early

The *greedy* learner shows each answer once, then always shows the answer with the best average so far. It can lock onto a wrong answer forever: if A's first thumb is down, A's average is $$0$$, and if B or C got a thumb up, that answer's average stays above $$0$$, so A is never shown again and its average is never corrected.

<div class="example" markdown="1">

**Example: how often greedy abandons A**

A's first thumb is down with probability $$0.3$$. At least one of B and C gets a thumb up with probability $$1-0.5\times0.8=0.6$$. Both happen with probability $$0.3\times0.6=0.18$$: in at least $$18\%$$ of runs, greedy never shows A again after the first round. (The simulation finds about $$30\%$$, because A can also lose its lead later.) This probability does not shrink with more rounds, so in those runs greedy loses at least $$0.2$$ per round forever: its regret grows linearly.

</div>

The simplest fix, *$$\varepsilon$$-greedy*, shows a uniformly random answer with probability $$\varepsilon$$ and the greedy answer otherwise. Every answer keeps being tried, so every average converges. But it explores *blindly* and forever: C, clearly the worst after a few dozen shows, is still shown in about $$3\%$$ of rounds ($$\varepsilon/3$$), so its regret also grows linearly, only more slowly.

<div class="llmlink" markdown="1">

**LLM link: greedy decoding is the greedy bandit**

Sampling a language model at temperature $$0$$ is the greedy strategy: always the most likely answer. [Sampling responses for training](generation) explained why RL cannot learn from it: every sample is the same, so there is nothing to compare. Sampling at temperature $$1$$ is the language-model version of exploration. Unlike $$\varepsilon$$-greedy, it explores in proportion to the model's own probabilities, so an answer the model considers very unlikely is almost never tried.

</div>

## Exploring where it is informative

Two classic methods explore where the evidence is thin, using the number of shows behind each average.

-   **UCB** (upper confidence bound) adds an optimism bonus to each average, large for answers shown rarely, and shows the answer with the highest sum. A rarely shown answer gets the benefit of the doubt until its average is trustworthy.
-   **Thompson sampling** keeps a probability distribution of belief over each answer's rate, draws one plausible rate per answer, and shows the answer whose draw is highest. An answer is shown as often as it is believed to be the best, and the beliefs narrow as evidence comes in.

Both have regret that grows only logarithmically with the number of rounds, which is the best possible; [Classic bandit algorithms](bandits) gives the formulas and the proofs. On the running example, Thompson sampling wins.

## Why the policy gradient carries over

Why build everything on a method that came second? Because the race is run on the wrong track for our purposes.

-   **Per-answer statistics need repeats.** UCB and Thompson sampling keep an average and a count *per answer*, useful only if the same answer comes up again and again. A language model can write about $$\vert\mathcal V\vert^T$$ different responses, and the same response is essentially never sampled twice.
-   **Weights generalize.** The policy gradient keeps no per-answer statistics: what it learns is stored in the model's weights, so a better answer to one prompt also shifts the answers to similar prompts.
-   **The start is already good.** The pretrained and SFT model is a reasonable policy; the gradient bandit's strong second place owes much to starting from the SFT policy, which already favors A.

The cost is the one the table shows: the policy gradient explores only as much as its own randomness allows. Thompson sampling's beliefs narrow only as evidence comes in; a softmax policy has no notion of evidence, and once it has sharpened it rarely tries anything else, right or wrong. That is why RL for language models watches the policy's [entropy](entropy-kl#definitions) closely: a model whose entropy has collapsed has stopped discovering better answers.

<div class="keyidea" markdown="1">

**Key idea**

Per-answer averages explore well but need repeated answers, which language models never produce. The policy gradient needs no repeats and generalizes through the weights, but explores only through its own sampling.

</div>

**The vanilla method.** Explore by sampling at temperature $$1$$ from the current policy, and monitor its entropy.

**Its limits.** Nothing directs exploration toward informative answers; a sharp policy stops exploring. So far there was also only one prompt. The next page adds many.
