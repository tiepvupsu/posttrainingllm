---
layout: "section"
lang: "en"
title: "Exploration: learning only from what you sample"
slug: "exploration"
permalink: "/exploration"
---

[The policy gradient](policy-gradient) adjusts the model's probabilities directly. There is another approach: estimate how good each answer is, then show the best one. This page explains that approach on one prompt, races it against the policy gradient, and shows why the policy gradient is still the one that carries over to language models.

The setting is the [noisy running example](policy-gradient#when-the-reward-is-noisy), stated precisely:

<div class="theorem theorem-definition" id="def:bandit" markdown="1">

**Definition (Stochastic $$K$$-armed bandit)**

A bandit has $$K$$ actions, or *arms*, $$a\in\{1,\dots,K\}$$. Each arm has a reward distribution with mean $$\mu_a$$, unknown to the learner. In each round the learner chooses an arm $$a$$, possibly at random, using only past arms and rewards, and observes a reward $$r$$ drawn from that arm's distribution. It observes nothing about the arms it did not choose.

</div>

## Estimating an arm's mean

The natural estimate of $$\mu_a$$ is the average of the rewards seen from arm $$a$$ so far. After $$n$$ rewards $$r_1,\dots,r_n$$ from one arm, the average $$\hat\mu_n=\frac1n\sum_{i=1}^nr_i$$ can be kept up to date with one number per arm:

$$
\hat\mu_n=\hat\mu_{n-1}+\frac1n\big(r_n-\hat\mu_{n-1}\big). \label{eq:incremental}
$$

<div class="derivation" markdown="1">

**Step by step: the running average**

1. **Split off the last reward.** $$\hat\mu_n=\frac1n\big(r_n+\sum_{i=1}^{n-1}r_i\big)=\frac1n\big(r_n+(n-1)\hat\mu_{n-1}\big)$$.
2. **Regroup.** $$\frac{n-1}n\hat\mu_{n-1}=\hat\mu_{n-1}-\frac1n\hat\mu_{n-1}$$, so $$\hat\mu_n=\hat\mu_{n-1}+\frac1n(r_n-\hat\mu_{n-1})$$.

For rewards $$1,0,1$$: $$\hat\mu_1=1$$, $$\hat\mu_2=1+\frac12(0-1)=0.5$$, $$\hat\mu_3=0.5+\frac13(1-0.5)=0.667$$.

</div>

This form, *old estimate plus step size times error*, reappears in every method that learns values. The average is unbiased, and its standard error is $$\sqrt{\mu_a(1-\mu_a)/n}$$ for a thumbs-up reward ([Monte Carlo estimates](monte-carlo#sample-means-and-their-noise)). For answer A after four shows, that is $$\sqrt{0.21/4}=0.23$$, more than the gap of $$0.2$$ between A and B. Telling A from B takes dozens of shows.

<div class="example" markdown="1">

**Example: picking the best average is biased upward**

Show each answer once and report the largest of the three thumbs as an estimate of the best answer's mean, $$\mu_A=0.7$$. The largest is $$0$$ only if all three thumbs are down, with probability $$0.3\times0.5\times0.8=0.12$$. So the estimate averages $$1-0.12=0.88$$, not $$0.7$$: it is biased upward by $$0.18$$ ([bias](bias-variance#bias-variance-and-the-error)). Each average is unbiased on its own, but *choosing the largest* favors whichever answer got lucky. This upward bias of a maximum returns as the winner's curse of best-of-$$N$$ and as the reason classic value-based RL overestimates.

</div>

{% include practice.html notebook="policy_gradient" exercise="7" functions="update_mean" %}

## Learning while earning

The last sentence of [the definition](#def:bandit) is what makes a bandit hard. If showing one answer revealed every answer's reward, we could simply show the answer with the best average so far. With *bandit feedback*, the only way to learn about an answer is to show it, and showing an answer we believe is worse costs reward now. This is the *exploration–exploitation trade-off*.

A learner that must learn while earning is scored by its *regret*: the reward lost relative to always choosing the best arm. Write $$\mu^\star=\max_a\mu_a$$ for the best mean and $$\Delta_a=\mu^\star-\mu_a$$ for the *gap* of arm $$a$$. If arm $$a$$ is chosen $$N(a)$$ times in $$T$$ rounds,

$$
\mathrm{Reg}(T)=T\mu^\star-\E\Big[\sum_{\text{rounds}}\mu_{a}\Big]=\sum_a\Delta_a\,\E[N(a)], \label{eq:regret}
$$

since each round on arm $$a$$ loses $$\Delta_a$$ on average. Low regret means choosing bad arms rarely, and the worse the arm, the more rarely. (Here $$T$$ counts rounds, not tokens: the bandit has no tokens.)

<div class="example" markdown="1">

**Example: regret on the running example**

The gaps are $$\Delta=(0,\ 0.2,\ 0.5)$$ for A, B and C. A learner that shows A $$80$$ times, B $$15$$ times and C $$5$$ times in $$100$$ rounds earns $$80(0.7)+15(0.5)+5(0.2)=64.5$$ thumbs-up on average, against $$100(0.7)=70$$ for always showing A. Its regret is $$5.5$$. Through the gaps: $$15(0.2)+5(0.5)=3+2.5=5.5$$. The five shows of C cost almost as much as the fifteen shows of B.

</div>

{% include practice.html notebook="policy_gradient" exercise="8" functions="regret" %}

## The race

Five learners face the [noisy running example](policy-gradient#when-the-reward-is-noisy): answers A, B, C with thumbs-up rates $$\mu=(0.7,0.5,0.2)$$, $$500$$ rounds, averaged over $$2{,}000$$ runs. The gradient bandit ([REINFORCE with a mean baseline](pg-baselines#eq:gradient-bandit)) starts from the SFT policy $$(0.5,0.3,0.2)$$; the others start knowing nothing.

| method | regret | shows of A / B / C | P(A), end |
|:--|:--:|:--:|:--:|
| greedy | $$37.8$$ | $$352$$ / $$121$$ / $$27$$ | $$0.71$$ |
| $$\varepsilon$$-greedy ($$0.1$$) | $$20.5$$ | $$427$$ / $$53$$ / $$20$$ | $$0.92$$ |
| UCB1 | $$31.3$$ | $$385$$ / $$88$$ / $$28$$ | $$0.87$$ |
| Thompson sampling | $$\mathbf{10.8}$$ | $$458$$ / $$34$$ / $$8$$ | $$\mathbf{0.98}$$ |
| gradient bandit | $$16.4$$ | $$444$$ / $$39$$ / $$17$$ | $$0.97$$ |

Regret is the reward lost to always showing A, [](#eq:regret); "P(A), end" is the fraction of the last $$50$$ rounds in which A was shown. Each row can be checked against the gaps $$\Delta=(0,0.2,0.5)$$: for Thompson sampling, $$34(0.2)+8(0.5)=10.8$$. The rest of this page explains the rows.

## Greedy: exploiting too early

The *greedy* learner shows each answer once, then always shows the answer with the best average so far. It can lock onto a wrong answer forever: if A's first thumb is down, A's average is $$0$$, and if B or C got a thumb up, that answer's average stays above $$0$$, so A is never shown again and its average is never corrected.

<div class="example" markdown="1">

**Example: how often greedy abandons A**

A's first thumb is down with probability $$0.3$$. At least one of B and C gets a thumb up with probability $$1-0.5\times0.8=0.6$$. Both happen with probability $$0.3\times0.6=0.18$$: in at least $$18\%$$ of runs, greedy never shows A again after the first round. (The simulation finds about $$30\%$$, because A can also lose its lead later.) This probability does not shrink with more rounds, so in those runs greedy loses at least $$0.2$$ per round forever: its regret grows linearly.

</div>

The simplest fix, *$$\varepsilon$$-greedy*, shows a uniformly random answer with probability $$\varepsilon$$ and the greedy answer otherwise. Every answer keeps being tried, so every average converges. But it explores *blindly* and forever: C, clearly the worst after a few dozen shows, is still shown in about $$3\%$$ of rounds ($$\varepsilon/3$$), so its regret also grows linearly, only more slowly.

<div class="llmlink" markdown="1">

**LLM link: greedy decoding is the greedy bandit**

Sampling a language model at temperature $$0$$ is the greedy strategy: always the most likely answer, so every sample is the same and there is nothing to learn from ([Sampling responses for training](training-samples)). Sampling at temperature $$1$$ is the language-model version of exploration. Unlike $$\varepsilon$$-greedy, it explores in proportion to the model's own probabilities, so an answer the model considers very unlikely is almost never tried.

</div>

## Exploring where it is informative

Two classic methods explore where the evidence is thin, using the number of shows behind each average.

-   **UCB** (upper confidence bound) adds an optimism bonus to each average, large for answers shown rarely, and shows the answer with the highest sum. A rarely shown answer gets the benefit of the doubt until its average is trustworthy.
-   **Thompson sampling** keeps a probability distribution of belief over each answer's rate, draws one plausible rate per answer, and shows the answer whose draw is highest. An answer is shown as often as it is believed to be the best, and the beliefs narrow as evidence comes in.

Both have regret that grows only logarithmically with the number of rounds, which is the best possible; [Classic bandit algorithms](bandits) gives the formulas and the proofs. On the running example, Thompson sampling wins. UCB1 trails $$\varepsilon$$-greedy here because its bonus keeps re-testing B and C, which pays off only over longer runs.

{% include practice.html notebook="policy_gradient" exercise="9" functions="epsilon_greedy, ucb_scores" %}

## Why the policy gradient carries over

Why build everything on a method that came second? Because the race is run on the wrong track for our purposes.

-   **Per-answer statistics need repeats.** UCB and Thompson sampling keep an average and a count *per answer*, useful only if the same answer comes up again and again. A language model can write about $$\vert\mathcal V\vert^T$$ different responses, and the same response is essentially never sampled twice.
-   **Weights generalize.** The policy gradient keeps no per-answer statistics: what it learns is stored in the model's weights, so a better answer to one prompt also shifts the answers to similar prompts.
-   **The start is already good.** The pretrained and SFT model is a reasonable policy; the gradient bandit's strong second place owes much to starting from the SFT policy, which already favors A.

The cost is the one the table shows: the policy gradient explores only as much as its own randomness allows. Unlike Thompson sampling's beliefs, a softmax policy has no notion of evidence: once it has sharpened, it rarely tries anything else, right or wrong. That is why RL for language models watches the policy's [entropy](entropy-kl#definitions) closely: a model whose entropy has collapsed has stopped discovering better answers.

<div class="keyidea" markdown="1">

**Key idea**

Per-answer averages explore well but need repeated answers, which language models never produce. The policy gradient needs no repeats and generalizes through the weights, but explores only through its own sampling.

</div>

**The vanilla method.** Explore by sampling at temperature $$1$$ from the current policy, and monitor its entropy.

**Its limits.** Nothing directs exploration toward informative answers; a sharp policy stops exploring.
