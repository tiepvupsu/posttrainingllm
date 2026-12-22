---
layout: "section"
lang: "en"
title: "Classic bandit algorithms"
slug: "bandits"
permalink: "/bandits"
---

[The noisy running example](policy-gradient#when-the-reward-is-noisy) and [exploration](exploration) introduced bandits on one prompt, and explained why the policy gradient, not the classic algorithms, carries over to language models. This page collects the classic algorithms: how regret is measured, how fast averages concentrate, and three ways to explore ($$\varepsilon$$-greedy, UCB and Thompson sampling), with their guarantees and a race on a standard testbed.

**Notation.** There are $$K$$ arms (actions). Arm $$a$$ pays a random reward with mean $$\mu_a$$. In round $$t$$ the algorithm pulls arm $$a_t$$. $$N_t(a)$$ is the number of pulls of arm $$a$$ before round $$t$$, and $$\hat\mu_t(a)$$ the average of their rewards.

## Regret

Write $$\mu^\star=\max_a\mu_a$$, $$a^\star$$ for an arm achieving it, and $$\Delta_a=\mu^\star-\mu_a\ge0$$ for the *gap* of arm $$a$$. As in [exploration](exploration#learning-while-earning), the (expected) *regret* after $$T$$ rounds is the reward lost relative to always playing $$a^\star$$:

$$
\mathrm{Reg}(T)=T\mu^\star-\E\Big[\sum_{t=1}^{T}\mu_{a_t}\Big].
$$

Regret is the natural score for an algorithm that must learn while earning. Its growth rate is what matters: an algorithm that never stops making mistakes has regret linear in $$T$$; a good one has regret that grows only logarithmically.

<div class="theorem theorem-lemma" id="lem:regret-decomp" markdown="1">

**Lemma (Regret decomposition)**

Let $$N(a)$$ be the number of times arm $$a$$ is pulled in rounds $$1,\dots,T$$. Then

$$
\mathrm{Reg}(T)=\sum_{a=1}^{K}\Delta_a\,\E[N(a)].
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the regret decomposition**

1. **Group the rounds by arm.** $$\sum_t\mu_{a_t}=\sum_a\mu_aN(a)$$, and $$T=\sum_aN(a)$$.
2. **Subtract.** $$T\mu^\star-\sum_t\mu_{a_t}=\sum_a(\mu^\star-\mu_a)N(a)=\sum_a\Delta_aN(a)$$.
3. **Take expectations.**

</div>

So low regret means pulling each bad arm rarely, and the worse the arm, the more rarely. Every algorithm below can be read through this lemma.

<div class="example" markdown="1">

**Example: computing regret two ways**

Three arms with means $$\mu=(0.5,0.4,0.2)$$, so $$\Delta=(0,0.1,0.3)$$. Over $$T=1{,}000$$ rounds an algorithm pulls them $$800$$, $$150$$ and $$50$$ times.

-   **Directly.** It earned $$800(0.5)+150(0.4)+50(0.2)=470$$ in expectation, against $$1{,}000(0.5)=500$$ for always pulling the best arm. Regret $$30$$.
-   **By the lemma.** $$0\cdot800+0.1\cdot150+0.3\cdot50=15+15=30$$.

The decomposition shows where the loss came from: the $$50$$ pulls of the worst arm cost as much as the $$150$$ pulls of the mediocre one.

</div>

## How fast averages concentrate

For rewards in $$[0,1]$$, or rewards with Gaussian-like tails such as $$\mathcal N(\mu_a,1)$$, *Hoeffding's inequality* bounds how far an average of $$n$$ samples strays from the mean:

$$
\Pr\big[\hat\mu(a)-\mu_a\ge\epsilon\big]\le e^{-n\epsilon^2/2},\qquad
\Pr\big[\hat\mu(a)-\mu_a\le-\epsilon\big]\le e^{-n\epsilon^2/2}. \label{eq:hoeffding}
$$

The error after $$n$$ pulls is of order $$1/\sqrt n$$. To tell apart two arms whose means differ by $$\Delta$$, we need on the order of $$1/\Delta^2$$ pulls of each. That single fact explains the shape of every regret bound on this page.

<div class="example" markdown="1">

**Example: how many pulls?**

How many samples does an arm need so that its estimate is at most $$\epsilon=0.1$$ too high, with probability at least $$95\%$$?

1.  **Set the bound to the allowed failure rate.** $$e^{-n\epsilon^2/2}\le\delta=0.05$$.
2.  **Solve for $$n$$.** $$n\ge2\ln(1/\delta)/\epsilon^2=2(3.0)/0.01\approx600$$.
3.  **Halve $$\epsilon$$.** At $$\epsilon=0.05$$, $$n\approx2{,}400$$: four times as many.

This is the familiar sample-size arithmetic of A/B testing, and the same square root as in [the standard error](monte-carlo#sample-means-and-their-noise): detecting an effect half as large needs four times the data.

</div>

## Greedy and ε-greedy

**Greedy.** Pull each arm once, then always pull $$\argmax_a\hat\mu_t(a)$$. Greedy can lock onto a bad arm forever. If the best arm's first reward happens to be low, its estimate is low, it is never pulled again, and its estimate never gets corrected. The probability of that event does not shrink with $$T$$, so greedy has linear regret. Sampling a language model at temperature $$0$$ is this greedy strategy.

**$$\varepsilon$$-greedy.** With probability $$\varepsilon$$ pull a uniformly random arm, otherwise the greedy arm. Every arm is now pulled about $$\varepsilon T/K$$ times, so every estimate converges and the greedy choice is eventually right. But exploration never stops: each round still pays $$\frac{\varepsilon}{K}\sum_a\Delta_a$$ in expected regret from random pulls, so $$\mathrm{Reg}(T)\ge\frac{\varepsilon T}{K}\sum_a\Delta_a$$, again linear. Decaying $$\varepsilon_t$$ like $$1/t$$ fixes the rate in theory, but the right constant depends on the unknown gaps.

The deeper flaw is that $$\varepsilon$$-greedy explores *blindly*: an arm that is clearly terrible after $$100$$ pulls is explored as often as one nearly tied with the leader. The next two methods explore where it is informative.

## Upper confidence bounds

The principle is *optimism in the face of uncertainty*: act as if each arm is as good as it plausibly could be. By [Hoeffding](#eq:hoeffding), with probability at least $$1-\delta$$, $$\mu_a\le\hat\mu(a)+\sqrt{2\ln(1/\delta)/n}$$. Letting $$\delta$$ shrink with time gives the UCB1 rule ([Auer, Cesa-Bianchi, and Fischer 2002](#ref-auer2002)):

$$
a_t=\argmax_a\Big[\hat\mu_t(a)+\sqrt{\frac{2\ln t}{N_t(a)}}\Big]. \label{eq:ucb1}
$$

An arm is pulled either because its estimate is high (exploitation) or because its bonus is high, meaning it has been tried rarely (exploration). As $$N_t(a)$$ grows the bonus shrinks; as $$t$$ grows it slowly grows again, so no arm is abandoned forever.

<div class="example" markdown="1">

**Example: one UCB decision**

At round $$t=100$$, arm A has $$\hat\mu=0.60$$ after $$80$$ pulls and arm B has $$\hat\mu=0.40$$ after $$20$$ pulls. $$2\ln100=9.21$$.

-   **A:** bonus $$\sqrt{9.21/80}=0.34$$, index $$0.60+0.34=0.94$$.
-   **B:** bonus $$\sqrt{9.21/20}=0.68$$, index $$0.40+0.68=1.08$$.

UCB pulls B: its estimate is lower, but it is uncertain enough that it might still be the better arm. If B's next pulls are poor, its estimate falls and its bonus shrinks, and A takes over.

</div>

<div class="theorem theorem-theorem" id="thm:ucb" markdown="1">

**Theorem (UCB1 regret)**

For rewards in $$[0,1]$$, UCB1 satisfies

$$
\mathrm{Reg}(T)\le\sum_{a:\Delta_a>0}\frac{8\ln T}{\Delta_a}+\Big(1+\frac{\pi^2}{3}\Big)\sum_a\Delta_a.
$$

</div>

*Proof idea.* By the [regret decomposition](#lem:regret-decomp) it suffices to bound $$\E[N(a)]$$ for a suboptimal arm. Once arm $$a$$ has $$n\ge8\ln T/\Delta_a^2$$ pulls, its bonus is below $$\Delta_a/2$$, so it can be chosen only if its estimate is too high by $$\Delta_a/2$$ or the best arm's upper bound is too low. By Hoeffding, each of those events has probability at most $$t^{-4}$$ per round, and summing over rounds gives the constant term.

This is essentially the best possible. [Lai and Robbins 1985](#ref-lai1985) showed that any algorithm that is good on every bandit must pull each suboptimal arm at least about $$\ln T/\KL(p_a\Vert p_{a^\star})$$ times, where $$p_a$$ is arm $$a$$'s reward distribution. For unit-variance Gaussians $$\KL=\Delta_a^2/2$$, so regret must grow at least like $$\sum_a(2/\Delta_a)\ln T$$. Logarithmic regret is the target, and UCB1 hits it up to a constant.

<div class="llmlink" markdown="1">

**LLM link: optimism in language-model training**

Explicit bonuses like UCB's are rare in LLM post-training, because there is no count $$N_t(a)$$ for a response that is never sampled twice. The idea appears in other forms: [GRPO's](grpo#prop:group) normalization gives the largest push to a rare success on a hard prompt, and methods that keep the policy's entropy from collapsing keep rarely tried responses alive.

</div>

## Thompson sampling

UCB adds a fixed optimism bonus. Thompson sampling ([Thompson 1933](#ref-thompson1933); [Russo and others 2018](#ref-russo2018)) gets the same effect from a *belief* about each arm's mean. Keep a posterior distribution over each $$\mu_a$$; each round, draw one sample $$\tilde\mu_a$$ from each arm's posterior and pull $$\argmax_a\tilde\mu_a$$. Equivalently, pull each arm with exactly the posterior probability that it is the best arm (*probability matching*).

-   **Success/failure rewards:** with a uniform $$\mathrm{Beta}(1,1)$$ prior, the posterior after $$S_a$$ successes and $$F_a$$ failures is $$\mathrm{Beta}(1+S_a,1+F_a)$$.
-   **Gaussian rewards** with unit noise and prior $$\mathcal N(0,1)$$: the posterior after $$n_a$$ pulls with reward sum $$S_a$$ is $$\mathcal N\big(S_a/(n_a+1),\,1/(n_a+1)\big)$$.

<div class="example" markdown="1">

**Example: Thompson sampling on two arms**

-   **Arm A:** $$3$$ successes in $$4$$ pulls, posterior $$\mathrm{Beta}(4,2)$$, mean $$0.67$$, standard deviation $$0.18$$.
-   **Arm B:** $$30$$ successes in $$50$$ pulls, posterior $$\mathrm{Beta}(31,21)$$, mean $$0.60$$, standard deviation $$0.07$$.

Each round draws one sample from each posterior and pulls the larger. A is pulled about $$66\%$$ of the time, exactly the posterior probability that A has the higher rate. Greedy would pull A always, on four pulls of evidence; Thompson sampling keeps hedging until the evidence is in.

</div>

*In code:*

```python
rng = np.random.default_rng(0)
a = rng.beta(4, 2, 1_000_000)      # draws from A's posterior
b = rng.beta(31, 21, 1_000_000)    # draws from B's posterior
print(f"P(pull A) = {(a > b).mean():.2f}")
```

*Output:*

```
P(pull A) = 0.66
```

An arm with few pulls has a wide posterior and is sometimes sampled high, so it gets explored; an arm that is confidently bad is almost never sampled above the leader, so it is not. Thompson sampling also achieves the Lai–Robbins rate for success/failure and Gaussian bandits ([Agrawal and Goyal 2012](#ref-agrawal2012)), and it is usually the strongest of these methods in practice. It extends easily: any model with a posterior, such as Bayesian logistic regression on features, gives a Thompson sampler.

<div class="llmlink" markdown="1">

**LLM link: sampling as exploration**

Thompson sampling explores by sampling from a distribution of beliefs; a policy-gradient learner explores by sampling from its policy. Beliefs narrow only as evidence comes in, while a softmax policy can sharpen before it has seen enough. [Exploration](exploration#why-the-policy-gradient-carries-over) explains why that is the price language models pay.

</div>

## Comparing the methods

[The figure below](#fig:bandit-algorithms) races five methods on the same 10-armed Gaussian testbed ($$\mu_a\sim\mathcal N(0,1)$$, unit noise, $$2{,}000$$ rounds, $$400$$ runs): the four above and the [gradient bandit](pg-baselines#eq:gradient-bandit), a softmax policy gradient with a running-mean baseline.

<figure id="fig:bandit-algorithms" markdown="1">

![Figure]({{ '/assets/figures/bandit-algorithms.png' | relative_url }})

<figcaption markdown="span">Cumulative regret (left) and probability of pulling the best arm (right, 20-step moving average) on the 10-armed testbed, averaged over 400 runs.</figcaption>
</figure>

| method                              | regret at $$t=2{,}000$$ | P(best), last 100 rounds |
|:------------------------------------|:-----------------------:|:------------------------:|
| greedy                              |         $$231$$         |         $$0.70$$         |
| $$\varepsilon$$-greedy ($$\varepsilon=0.1$$) |   $$413$$      |         $$0.83$$         |
| UCB1                                |         $$106$$         |         $$0.94$$         |
| Thompson sampling                   |       **$$77$$**        |       **$$0.95$$**       |
| softmax policy gradient + baseline  |         $$211$$         |         $$0.86$$         |

The curves match the theory.

-   **Greedy's regret is a straight line:** in $$30\%$$ of runs it locked onto the wrong arm.
-   **$$\varepsilon$$-greedy** finds the best arm more often but pays a constant exploration tax, so its regret also grows linearly, and it is the worst here by round $$2{,}000$$.
-   **UCB1 and Thompson sampling** bend toward logarithmic growth.
-   **The policy gradient** learns fast early, then flattens at $$86\%$$, because a softmax policy reduces the probability of bad arms only gradually; it never "knows" how uncertain it is.

On the three-answer running example, over only $$500$$ rounds, the order is different: UCB1 does worse than $$\varepsilon$$-greedy, because its bonus keeps re-testing the wrong answers, which pays off only over longer horizons ([exploration](exploration)).

<div class="keyidea" markdown="1">

**Key idea**

Regret is the sum of gaps times pulls. Telling arms apart takes about $$1/\Delta^2$$ pulls, so the best achievable regret grows like $$\ln T/\Delta$$. UCB reaches it with an optimism bonus, Thompson sampling with posterior draws; greedy and fixed $$\varepsilon$$-greedy do not.

</div>

**Its limits for language models.** All of these keep an average and a count per arm, which helps only if the same arm comes up again and again. A language model never writes the same long response twice, so post-training uses the policy gradient, which keeps no per-arm statistics and generalizes through the weights ([why the policy gradient carries over](exploration#why-the-policy-gradient-carries-over)).

## References

Agrawal, Shipra, and Navin Goyal. 2012. "Analysis of Thompson Sampling for the Multi-Armed Bandit Problem." In *Conference on Learning Theory*.
{: #ref-agrawal2012 .csl-entry}

Auer, Peter, Nicolò Cesa-Bianchi, and Paul Fischer. 2002. "Finite-Time Analysis of the Multiarmed Bandit Problem." *Machine Learning* 47: 235–56.
{: #ref-auer2002 .csl-entry}

Lai, Tze Leung, and Herbert Robbins. 1985. "Asymptotically Efficient Adaptive Allocation Rules." *Advances in Applied Mathematics* 6: 4–22.
{: #ref-lai1985 .csl-entry}

Russo, Daniel, Benjamin Van Roy, Abbas Kazerouni, Ian Osband, and Zheng Wen. 2018. "A Tutorial on Thompson Sampling." *Foundations and Trends in Machine Learning* 11: 1–96.
{: #ref-russo2018 .csl-entry}

Thompson, William R. 1933. "On the Likelihood That One Unknown Probability Exceeds Another in View of the Evidence of Two Samples." *Biometrika* 25: 285–94.
{: #ref-thompson1933 .csl-entry}
