---
layout: "section"
lang: "en"
title: "Expectations and Monte Carlo estimates"
slug: "monte-carlo"
permalink: "/monte-carlo"
---

Many quantities in post-training, such as a model’s accuracy on a prompt, are averages over every response the model could write. This page shows why they cannot be computed exactly, and how to estimate them from a handful of samples.

## The expectation of a function

Let $$X$$ be a random variable that takes values $$x$$ with probabilities $$\Pr(X=x)$$, and let $$f$$ be a function that turns each value into a number we care about. For a language model, $$X$$ is a response and $$f(X)$$ is, for example, its reward, its length or its log-probability. The *expectation* of $$f(X)$$ is the average of $$f$$ over all values of $$X$$, each weighted by its probability:

$$
\E[f(X)]=\sum_x f(x)\,\Pr(X=x) . \label{eq:lotus}
$$

The sum runs over *all* possible values of $$X$$, so you never need the distribution of $$f(X)$$ itself. If $$X$$ is one of $$N$$ equally likely items, every probability is $$1/N$$ and [](#eq:lotus) is the plain average $$\frac1N\sum_{i=1}^Nf(x_i)$$. If $$X$$ is continuous with density $$p(x)$$, the sum becomes an integral, $$\int f(x)\,p(x)\,dx$$.

<div class="example" markdown="1">

**Example: a die, then the running example**

Let $$X$$ be a fair die roll and $$f(x)=x^2$$. Each face has probability $$1/6$$, so

$$
\E[X^2]=\frac{1+4+9+16+25+36}6=\frac{91}6\approx15.17 .
$$

This is not $$f(\E[X])=3.5^2=12.25$$: in general $$\E[f(X)]\ne f(\E[X])$$ unless $$f$$ is linear.

In the [running example](next-token#running-example), let $$X$$ be the answer: A, B or C, with probabilities $$0.5,0.3,0.2$$, and let $$f$$ be the reward: $$1$$ for A, else $$0$$. The expected reward is $$1\cdot0.5+0\cdot0.3+0\cdot0.2=0.5$$.

</div>

The catch is the number of terms. When $$X$$ is a whole response of $$T$$ tokens, it can be any of about $$\vert\mathcal V\vert^T$$ sequences. With a vocabulary of $$\vert\mathcal V\vert=150{,}000$$ (about the size of Qwen2.5’s) and $$T=100$$, that is about $$10^{518}$$, far more than the roughly $$10^{80}$$ atoms in the universe. The sum in [](#eq:lotus) cannot be computed, so we estimate it from samples instead.

## The law of large numbers

Why should an average of samples tell us anything about an expectation? Ten tosses of a fair coin can easily give seven heads; however, ten thousand tosses give a fraction very close to one half. The law of large numbers says this is no accident: the average of many independent draws from the same distribution converges to its expectation, for *any* distribution whose expectation is finite.

<div class="theorem theorem-theorem" id="thm:lln" markdown="1">

**Theorem (Weak law of large numbers)**

Let $$X_1,X_2,\dots$$ be independent draws from the same distribution, with mean $$\mu=\E[X_i]$$. Their sample mean $$\bar X_n=\frac1n\sum_{i=1}^nX_i$$ converges to the true expectation $$\mu$$: for every tolerance $$\varepsilon>0$$,

$$
\Pr\big(\vert\bar X_n-\mu\vert\ge\varepsilon\big)\to0\quad\text{as }n\to\infty . \label{eq:lln}
$$

</div>

Two conditions matter: the draws must be **independent**, and they must come from the **same distribution**.

Generating a response to a prompt is drawing one sample from the policy conditioned on that prompt, $$\bm a\sim\pit(\cdot\given s_0)$$. Responses generated this way, one after another with *fixed* weights $$\theta$$, satisfy both conditions: change the weights even slightly and the distribution is different. Note that the tokens inside one response do not satisfy them, since each depends on the ones before it. When the $$X_i$$ also have a finite variance $$\sigma^2$$, the law has a short proof.

<div class="derivation" markdown="1">

**Step by step: the law of large numbers from Chebyshev's inequality**

1. **The sample mean is centered on $$\mu$$.**

   $$
   \E[\bar X_n]=\frac1n\sum_i\E[X_i]=\mu.
   $$

2. **Its variance shrinks like $$1/n$$.** For independent draws, variances add:

   $$
   \Var(\bar X_n)=\frac1{n^2}\sum_i\Var(X_i)=\frac{\sigma^2}{n}.
   $$

3. **Chebyshev's inequality.** For any random variable $$Y$$ with mean $$m$$,

   $$
   \Pr\big(\vert Y-m\vert\ge\varepsilon\big)\le\frac{\Var(Y)}{\varepsilon^2}.
   $$

   The event $$\vert Y-m\vert\ge\varepsilon$$ means $$(Y-m)^2/\varepsilon^2\ge1$$, so its probability is at most $$\E[(Y-m)^2]/\varepsilon^2$$.
4. **Combine.** With $$Y=\bar X_n$$,

   $$
   \Pr\big(\vert\bar X_n-\mu\vert\ge\varepsilon\big)\le\frac{\sigma^2}{n\varepsilon^2}\to0 . \label{eq:chebyshev-lln}
   $$

</div>

The law says the average eventually gets close to the expectation, but not how many samples that takes. That number matters, because each sample from a language model is a full generation, which is slow and costly. The next section measures it.

## Sample means and their noise

In post-training we usually need to judge a policy by the responses it writes, for example by their average reward. The quantity we want is $$\E_{\bm a\sim\pit}[f(\bm a)]$$, the expectation of a score $$f$$ over responses drawn from the policy. The *Monte Carlo* estimate replaces the sum over all responses with an average over $$n$$ sampled ones:

$$
\hat\mu=\frac1n\sum_{i=1}^nf(\bm a_i),\qquad \bm a_i\sim\pit .
$$

It is unbiased, and by the law of large numbers it converges to the true value. Its noise is measured by the *standard error* $$\sigma/\sqrt n$$, the square root of the variance $$\sigma^2/n$$ from step 2 above, where $$\sigma$$ is the standard deviation of $$f$$ under $$\pit$$. Two things set it: how much $$f$$ varies from one response to the next ($$\sigma$$), and how many samples we average ($$n$$). For a reward of $$0$$ or $$1$$ with success rate $$p$$, $$\sigma=\sqrt{p(1-p)}\le0.5$$, so with $$100$$ samples the standard error is at most $$0.05$$. Because $$n$$ sits under a square root, in order to reduce the noise by half, we need $$4$$ times as many samples.

<div class="example" markdown="1">

**Example: estimating accuracy from samples**

In the running example, the model answers A, B or C with probabilities $$(0.5,0.3,0.2)$$, and only A is correct, so its true accuracy is $$0.5$$. Estimate it from $$10$$, $$100$$ and $$1{,}000$$ samples.

</div>

*In code:*

```python
rng = np.random.default_rng(0)
pi = np.array([0.5, 0.3, 0.2])     # P(answer A, B, C)
r = np.array([1.0, 0.0, 0.0])      # reward: A is correct
for n in [10, 100, 1000]:
    a = rng.choice(3, size=n, p=pi)            # n samples
    est, se = r[a].mean(), r[a].std() / np.sqrt(n)
    print(f"n={n:4d}: accuracy {est:.3f} +/- {se:.3f}")
```

*Output:*

```
n=  10: accuracy 0.300 +/- 0.145
n= 100: accuracy 0.460 +/- 0.050
n=1000: accuracy 0.487 +/- 0.016
```

With $$10$$ samples the estimate is $$0.3$$, two standard errors from the truth: a group of a few samples is that noisy. Comparing two models, or two training runs, needs enough samples that the difference is larger than this noise.

How accurate is such an estimate, and could a different rule do better with the same samples? [Bias and variance of an estimate](bias-variance) answers both.
