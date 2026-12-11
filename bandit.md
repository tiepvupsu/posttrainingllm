---
layout: "section"
lang: "en"
title: "One prompt, random rewards: the bandit view"
slug: "bandit"
permalink: "/bandit"
---

[Rejection sampling](rejection-sampling) learns from the model's own attempts, scored by a checker. Before asking what that loop optimizes, we state its setting precisely, and allow the score of an answer to be random.

## The setting

So far the answer key scored the discount prompt deterministically: A always earns $$1$$, B and C always earn $$0$$. Much real feedback is noisier. Show an answer to a user and ask for a thumbs-up: the same answer gets a thumbs-up from one user and not from the next.

<div class="example" markdown="1">

**Example: the noisy running example**

Show one of the three answers to a user, who gives a thumbs-up (reward $$1$$) or not (reward $$0$$). Suppose users like A $$70\%$$ of the time, B $$50\%$$ (its confident tone persuades some) and C $$20\%$$:

$$
\mu=(\mu_A,\mu_B,\mu_C)=(0.7,\ 0.5,\ 0.2),
$$

where $$\mu_a$$ is the *mean reward* of answer $$a$$. The learner does not know $$\mu$$; it sees only the thumbs of the answers it shows. A policy that shows the answers with the SFT probabilities $$(0.5,0.3,0.2)$$ earns, on average,

$$
J=\sum_a\pit(a)\,\mu_a=0.5(0.7)+0.3(0.5)+0.2(0.2)=0.54
$$

thumbs-up per answer. With the answer key, one try of each answer revealed everything. With noisy rewards, one try reveals little.

</div>

This setting is called a *bandit*. The name comes from slot machines ("one-armed bandits"): a row of $$K$$ machines with different, unknown payout rates, where the player learns a machine's rate only by playing it.

<div class="theorem theorem-definition" id="def:bandit" markdown="1">

**Definition (Stochastic $$K$$-armed bandit)**

A bandit has $$K$$ actions, or *arms*, $$a\in\{1,\dots,K\}$$. Each arm has a reward distribution with mean $$\mu_a$$, unknown to the learner. In each round the learner chooses an arm $$a$$, possibly at random, using only past arms and rewards, and observes a reward $$r$$ drawn from that arm's distribution. It observes nothing about the arms it did not choose.

</div>

**One action is a whole response.** The arm is the whole response, not one token. The model still writes the response token by token, but the reward arrives only at the end, so we treat the response as a single choice whose log-probability is the sum over its tokens ([the probability of a whole response](next-token#eq:seq-prob)). Part II takes the other view, in which each token is an action.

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

## Learning while earning

The last sentence of the definition is what makes a bandit hard. If showing one answer revealed every answer's reward, we could simply show the answer with the best average so far. With *bandit feedback*, the only way to learn about an answer is to show it, and showing an answer we believe is worse costs reward now. This is the *exploration–exploitation trade-off*.

A learner that must learn while earning is scored by its *regret*: the reward lost relative to always choosing the best arm. Write $$\mu^\star=\max_a\mu_a$$ for the best mean and $$\Delta_a=\mu^\star-\mu_a$$ for the *gap* of arm $$a$$. If arm $$a$$ is chosen $$N(a)$$ times in $$T$$ rounds,

$$
\mathrm{Reg}(T)=T\mu^\star-\E\Big[\sum_{\text{rounds}}\mu_{a}\Big]=\sum_a\Delta_a\,\E[N(a)], \label{eq:regret}
$$

since each round on arm $$a$$ loses $$\Delta_a$$ on average. Low regret means choosing bad arms rarely, and the worse the arm, the more rarely. (Here $$T$$ counts rounds, not tokens: the bandit has no tokens.)

<div class="example" markdown="1">

**Example: regret on the running example**

The gaps are $$\Delta=(0,\ 0.2,\ 0.5)$$ for A, B and C. A learner that shows A $$80$$ times, B $$15$$ times and C $$5$$ times in $$100$$ rounds earns $$80(0.7)+15(0.5)+5(0.2)=64.5$$ thumbs-up on average, against $$100(0.7)=70$$ for always showing A. Its regret is $$5.5$$. Through the gaps: $$15(0.2)+5(0.5)=3+2.5=5.5$$. The five shows of C cost almost as much as the fifteen shows of B.

</div>

<div class="keyidea" markdown="1">

**Key idea**

One prompt with a random reward per answer is a bandit: the learner sees the reward only of the answer it shows, so it must spend some rounds on answers it believes are worse in order to learn. Regret counts the cost.

</div>

Classic bandit algorithms keep one average per arm and decide from those averages which arm to try next; [Classic bandit algorithms](bandits) collects them. The method that matters for language models keeps no averages at all: it adjusts the model's probabilities directly, using only the samples it draws. That is the next page.
