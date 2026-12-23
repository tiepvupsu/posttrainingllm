---
layout: "section"
lang: "en"
title: "Baselines"
slug: "pg-baselines"
permalink: "/pg-baselines"
---

A *baseline* is a constant subtracted from the reward. It lets the model learn from its bad samples, which [REINFORCE](policy-gradient#reinforce) alone ignores: a below-average answer gets a negative weight and is pushed down. This page shows that it also makes the gradient less noisy, at no cost in bias.

## Baselines are free in expectation

The score has mean zero, so subtracting a constant $$b$$ from the reward does not change the expected update.

<div class="theorem theorem-lemma" id="lem:zero-mean" markdown="1">

**Lemma (Expected grad-log-prob)**

For any distribution $$p_\theta$$, $$\E_{z\sim p_\theta}[\grad\log p_\theta(z)]=0$$. Consequently, for any $$b$$ that does not depend on the sample, $$\E\big[(R-b)\grad\log p_\theta(z)\big]=\E\big[R\,\grad\log p_\theta(z)\big]$$.

</div>
<div class="derivation" markdown="1">

**Step by step: why the score averages to zero**

1. **Use the [log-derivative trick](policy-gradient#lem:score) with $$f(z)=1$$.** It gives $$\E_{z\sim p_\theta}[\grad\log p_\theta(z)]=\grad\,\E_{z\sim p_\theta}[1]=\grad1=0$$: the probabilities always add up to one, whatever $$\theta$$ is.
2. **Apply it to the baseline term.** $$\E[(R-b)\grad\log p_\theta]=\E[R\grad\log p_\theta]-b\cdot0$$.

</div>

Check it on the SFT policy with the [softmax scores](policy-gradient#eq:softmax-score): $$0.5(0.5,-0.3,-0.2)+0.3(-0.5,0.7,-0.2)+0.2(-0.5,-0.3,0.8)=(0,0,0)$$.

A good choice is the average reward, $$b\approx J$$. Then above-average responses get a positive weight and below-average ones a *negative* weight, so a sampled wrong answer is now pushed down directly instead of ignored. The update rule becomes

$$
\theta\gets\theta+\eta\,(r-b)\,(e_a-\pit), \label{eq:gradient-bandit}
$$

with step size $$\eta$$. On a [bandit](policy-gradient#when-the-reward-is-noisy) this is called the *gradient bandit algorithm* ([Sutton and Barto 2018, sec. 2.8](#ref-sutton2018)).

## How much a baseline reduces the noise

<div class="example" markdown="1">

**Example: three baselines on the running example**

Each sampled answer gives one gradient estimate $$(R-b)(e_a-\pit)$$, with $$R=(1,0,0)$$ and $$\pit=(0.5,0.3,0.2)$$. With $$b=0$$ the estimate is $$(0.5,-0.3,-0.2)$$ when A is sampled and $$(0,0,0)$$ otherwise. With $$b=0.5$$ it is $$(0.25,-0.15,-0.10)$$ for A, $$(0.25,-0.35,0.10)$$ for B and $$(0.25,0.15,-0.40)$$ for C, so a sampled B or C now lowers its own logit. All choices average to the true gradient $$(0.25,-0.15,-0.10)$$. They differ in how far single estimates scatter, measured by the *total variance* (the sum of the variances of the three components):

| baseline    | total variance | note |
|:------------|:--------------:|:-----|
| $$b=0$$     | $$0.095$$ | rejection-sampling weights |
| $$b=0.5=J$$ | $$0.060$$ | the average reward |
| $$b=0.31$$  | $$0.037$$ | the best constant for this example |

With $$b=0.5$$, the first component is $$0.25$$ whatever is sampled: the estimate of A's direction has no noise at all.

</div>

{% include practice.html notebook="policy_gradient" exercise="4" functions="gradient_estimates, total_variance" %}

<details markdown="1">
<summary>Show code</summary>

```python
pi = np.array([0.5, 0.3, 0.2]); R = np.array([1., 0, 0])
score = np.eye(3) - pi           # row a: e_a - pi
for b in [0.0, 0.5, 0.31]:
    g = (R - b)[:, None] * score # one estimate per answer
    mean = pi @ g                # average over a ~ pi
    var = (pi @ (g - mean)**2).sum()
    print(f"b={b:.2f} mean={mean} total var={var:.3f}")
```

*Output:*

```
b=0.00 mean=[ 0.25 -0.15 -0.1 ] total var=0.095
b=0.50 mean=[ 0.25 -0.15 -0.1 ] total var=0.060
b=0.31 mean=[ 0.25 -0.15 -0.1 ] total var=0.037
```

</details>

The effect is largest when all rewards share a big constant.

<div class="example" markdown="1">

**Example: a baseline can remove all the noise**

Two answers with fixed rewards $$\mu=(10,11)$$ and a uniform policy $$\pit=(0.5,0.5)$$, so $$J=10.5$$. By [the exact softmax gradient](policy-gradient#eq:softmax-exact), the true gradient is $$\pit(k)(\mu_k-J)=(-0.25,\,0.25)$$.

-   **No baseline.** Sampling answer 1 gives $$10\cdot(0.5,-0.5)=(5,-5)$$; answer 2 gives $$11\cdot(-0.5,0.5)=(-5.5,5.5)$$. The average is right, but each single estimate is twenty times larger than the signal and points the wrong way half the time.
-   **Baseline $$b=10.5$$.** Answer 1 gives $$(-0.5)(0.5,-0.5)=(-0.25,0.25)$$; answer 2 gives $$(0.5)(-0.5,0.5)=(-0.25,0.25)$$. Every sample equals the true gradient: zero variance.

The shared reward of $$10$$ carried no information about which answer is better; the baseline removes it.

</div>

## The best constant baseline

Because the mean of $$\hat g_b=(R-b)\grad\log\pit(a)$$ does not depend on $$b$$, minimizing its total variance is the same as minimizing its second moment $$\E\|\hat g_b\|^2$$.

<div class="theorem theorem-proposition" id="prop:bstar" markdown="1">

**Proposition (Optimal constant baseline)**

Write $$\psi(a)=\grad\log\pit(a)$$. The total variance of $$\hat g_b$$ is a convex quadratic in $$b$$, minimized at

$$
b^\star=\frac{\E[\,R\,\|\psi(a)\|^2\,]}{\E[\,\|\psi(a)\|^2\,]}. \label{eq:bstar}
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the best baseline**

1. **Write the second moment.** $$\E\|\hat g_b\|^2=\E[(R-b)^2\|\psi(a)\|^2]$$, a quadratic in $$b$$.
2. **Differentiate.** The derivative in $$b$$ is $$-2\E[(R-b)\|\psi(a)\|^2]$$.
3. **Set it to zero.** $$\E[R\|\psi\|^2]=b\,\E[\|\psi\|^2]$$, which gives [](#eq:bstar). The second derivative $$2\E\|\psi\|^2$$ is positive, so this is a minimum.

</div>

$$b^\star$$ is an average reward, weighted by the squared length of each answer's score. On the running example $$\|e_a-\pit\|^2$$ is $$0.38$$ for A, $$0.78$$ for B and $$0.98$$ for C, so

$$
b^\star=\frac{0.5(0.38)(1)}{0.5(0.38)+0.3(0.78)+0.2(0.98)}=\frac{0.19}{0.62}=0.31,
$$

the value in the table. It is below $$J=0.5$$ because the rarely sampled wrong answers have longer scores and so count more. When $$\|\psi(a)\|^2$$ is about the same for every answer, $$b^\star\approx J$$, which is why "subtract the mean reward" is the default. [The figure below](#fig:baseline-variance) checks this on a 5-armed bandit with means between $$3.1$$ and $$4.9$$: the total variance is $$14.08$$ at $$b=0$$, $$0.963$$ at the mean reward $$4.31$$, and $$0.948$$ at $$b^\star=4.17$$. The mean baseline gets $$99.8\%$$ of the achievable reduction.

<figure id="fig:baseline-variance" markdown="1">

![Figure]({{ '/assets/figures/baseline-variance.png' | relative_url }})

<figcaption markdown="span">Total variance of the one-sample gradient $$(r-b)(e_a-\pit)$$ as a function of the baseline $$b$$, for a fixed softmax policy on a 5-armed bandit with all-positive rewards. Curve: exact formula. Dots: Monte Carlo.</figcaption>
</figure>

{% include practice.html notebook="policy_gradient" exercise="5" functions="optimal_baseline" %}

## Without a baseline, positive rewards lock in

[The figure below](#fig:bandit) runs [](#eq:gradient-bandit) on 10 arms whose means are drawn around an offset $$c$$, with unit reward noise, $$\eta=0.1$$ and 200 runs, for three offsets, with $$b=0$$ or $$b$$ equal to the running mean reward.

| rewards centered at        | $$+4$$ | $$0$$ | $$-4$$ |
|:---------------------------|:------:|:-----:|:------:|
| P(best arm), with baseline | $$85.2\%$$ | $$85$$–$$88\%$$ | $$89.4\%$$ |
| P(best arm), no baseline   | $$50.2\%$$ | $$85$$–$$88\%$$ | $$73.0\%$$ |

(P(best arm) is how often the best arm is played over the last 100 rounds.)

<figure id="fig:bandit" markdown="1">

![Figure]({{ '/assets/figures/bandit-baseline.png' | relative_url }})

<figcaption markdown="span">Softmax policy gradient on a 10-armed bandit, with and without a running-mean baseline, for reward means centered at $$+4$$, $$0$$ and $$-4$$. Shaded: $$\pm2$$ standard errors over 200 runs.</figcaption>
</figure>

With $$b=0$$ and every reward positive, *every* sampled arm has its logit raised. The expected update is still right, but each actual update is dominated by *which* arm happened to be sampled, not by how good it was. A mediocre arm sampled a few times in a row grows its probability, gets sampled more, and grows further: a rich-get-richer lock-in. With all rewards negative, every sampled arm is pushed down, so the policy keeps fleeing whatever it just tried. Centering removes both.

<div class="llmlink" markdown="1">

**LLM link**

A checker that returns $$R\in\{0,1\}$$ is the positive case: without a baseline, every correct sample is reinforced and incorrect samples contribute nothing. A learned scorer whose outputs are all around $$+3$$ is worse. Every RL recipe for language models centers its rewards, with the mean of other samples for the same prompt, a leave-one-out mean or a learned value.

</div>

<div class="keyidea" markdown="1">

**Key idea**

Subtracting a baseline that does not depend on the sampled answer leaves the policy gradient unbiased and can cut its variance many times over. The mean reward is close to the best constant.

</div>

**The vanilla method.** REINFORCE with the mean reward as baseline: step along $$(R-b)\,\grad\log\pit(\bm a\given s_0)$$.

**Its limits.** The baseline must itself be estimated, which costs samples, and a single constant cannot fit prompts of different difficulty ([Many prompts](many-prompts) gives each prompt its own). The next page uses the baseline to see exactly what rejection sampling does.

## References

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}
