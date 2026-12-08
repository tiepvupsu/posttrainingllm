---
layout: "section"
lang: "en"
title: "Expectations and Monte Carlo estimates"
slug: "monte-carlo"
permalink: "/monte-carlo"
---

## The expectation of a function

Most averages in RL are averages of a *function* of a sample: the reward of a response, its length, its log-probability. For a random variable $$X$$ that takes values $$x$$ with probabilities $$\Pr(X=x)$$, the expectation of $$f(X)$$ weights each value of $$f$$ by the probability of the $$x$$ that produces it:

$$
\E[f(X)]=\sum_x f(x)\,\Pr(X=x) . \label{eq:lotus}
$$

The sum runs over the values $$X$$ can take, not over a list of samples. Two special cases help:

- If $$X$$ is one of $$N$$ equally likely items $$x_1,\dots,x_N$$ (a uniformly random member of a population), every probability is $$1/N$$, and [](#eq:lotus) is the plain average $$\frac1N\sum_{i=1}^Nf(x_i)$$.
- If $$X$$ is continuous with density $$p(x)$$, the sum becomes an integral, $$\E[f(X)]=\int f(x)\,p(x)\,dx$$.

The formula has a name, the *law of the unconscious statistician*: you never need the distribution of $$f(X)$$ itself, only that of $$X$$.

<div class="example" markdown="1">

**Example: a fair die**

Let $$X$$ be a fair die roll and $$f(x)=x^2$$. Each face has probability $$1/6$$, so

$$
\E[X^2]=\frac{1+4+9+16+25+36}6=\frac{91}6\approx15.17 .
$$

This is not $$f(\E[X])=3.5^2=12.25$$. In general $$\E[f(X)]\ne f(\E[X])$$ unless $$f$$ is linear: average first and then square, and the spread of $$X$$ is lost. (The gap here, $$91/6-12.25\approx2.92$$, is exactly the variance of the die.)

For a language model, take the discount prompt “A shirt costs $20 after a 20% discount. What was the original price?” and group its responses by answer: A ($25, correct), B ($24) or C ($16). If $$X$$ is the answer, with probabilities $$0.5,0.3,0.2$$, and $$f$$ is the reward ($$1$$ for A, else $$0$$), the expected reward is $$1\cdot0.5+0\cdot0.3+0\cdot0.2=0.5$$, the accuracy.

</div>

For a language model, $$X$$ is a whole response and the sum in [](#eq:lotus) has more terms than there are atoms in the universe. That is why we estimate it from samples instead, and why the next result matters.

## The law of large numbers

Why should an average of samples tell us anything about an expectation? Toss a fair coin ten times and you may well see seven heads; toss it ten thousand times and the fraction of heads will be very close to one half. The law of large numbers says that this always happens: the average of many independent draws settles on the expectation.

<div class="keyidea" markdown="1">

**The law of large numbers**

Let $$X_1,X_2,\dots$$ be independent draws from the same distribution, with mean $$\mu=\E[X_i]$$. Their sample mean $$\bar X_n=\frac1n\sum_{i=1}^nX_i$$ converges to $$\mu$$: for every tolerance $$\varepsilon>0$$,

$$
\Pr\big(\vert\bar X_n-\mu\vert\ge\varepsilon\big)\to0\quad\text{as }n\to\infty . \label{eq:lln}
$$

</div>

This is the *weak* law. The *strong* law says more, that $$\bar X_n\to\mu$$ with probability $$1$$, but the weak law is all we need. Two conditions matter: the draws must be **independent**, and they must come from the **same distribution**. Responses sampled for one prompt from a fixed policy satisfy both. The tokens inside one response do not, since each depends on the ones before it.

When the $$X_i$$ also have a finite variance $$\sigma^2$$, the law has a short proof.

<div class="derivation" markdown="1">

**Step by step: the law of large numbers from Chebyshev's inequality**

1. **The sample mean is centered on $$\mu$$.** $$\E[\bar X_n]=\frac1n\sum_i\E[X_i]=\mu$$.
2. **Its variance shrinks like $$1/n$$.** For independent draws, variances add: $$\Var(\bar X_n)=\frac1{n^2}\sum_i\Var(X_i)=\sigma^2/n$$.
3. **Chebyshev's inequality.** For any random variable $$Y$$ with mean $$m$$, $$\Pr(\vert Y-m\vert\ge\varepsilon)\le\Var(Y)/\varepsilon^2$$. The event $$\vert Y-m\vert\ge\varepsilon$$ means $$(Y-m)^2/\varepsilon^2\ge1$$, so its probability is at most $$\E[(Y-m)^2]/\varepsilon^2$$.
4. **Combine.** With $$Y=\bar X_n$$,

$$
\Pr\big(\vert\bar X_n-\mu\vert\ge\varepsilon\big)\le\frac{\sigma^2}{n\varepsilon^2}\to0 . \label{eq:chebyshev-lln}
$$

</div>

<div class="example" markdown="1">

**Example: how often is the average off by 0.1?**

The model's answer to the discount prompt is correct with probability $$p=0.5$$, so the reward $$X$$ is $$0$$ or $$1$$, with $$\mu=0.5$$ and $$\sigma^2=p(1-p)=0.25$$. How likely is the average reward of $$n$$ samples to miss $$0.5$$ by $$0.1$$ or more?

| samples $$n$$ | Chebyshev bound [](#eq:chebyshev-lln) | exact probability |
|---|---|---|
| $$10$$ | $$2.5$$ (says nothing) | $$0.75$$ |
| $$100$$ | $$0.25$$ | $$0.057$$ |
| $$1{,}000$$ | $$0.025$$ | $$3\times10^{-10}$$ |

With $$10$$ samples, missing by $$0.1$$ or more is the norm: only exactly five correct answers out of ten land closer. With $$1{,}000$$ it practically never happens. The bound is loose, but it goes to zero, and that is all the law claims.

</div>

The law of large numbers promises that the average gets there. It does not say how many samples that takes, and for a language model every sample is a full generation. How to compare estimators by their bias and variance, and when a biased one is better, is in [Bias and variance of an estimate](bias-variance).

## Sample means and their noise

The expectation of a function $$f$$ of a response, $$\E_{\bm a\sim\pit}[f(\bm a)]$$, sums over every possible response, far too many to enumerate. The *Monte Carlo* estimate draws $$n$$ responses and averages:

$$
\hat\mu=\frac1n\sum_{i=1}^nf(\bm a_i),\qquad \bm a_i\sim\pit .
$$

It is unbiased: its expectation is the true value. By the law of large numbers it converges to that value as $$n$$ grows. Its noise is measured by the *standard error* $$\sigma/\sqrt n$$, the square root of the variance $$\sigma^2/n$$ from step 2 of the proof above, where $$\sigma$$ is the standard deviation of $$f$$ under $$\pit$$. For a reward of $$0$$ or $$1$$ with success rate $$p$$, $$\sigma=\sqrt{p(1-p)}$$, at most $$0.5$$. Halving the noise takes four times as many samples.

<div class="example" markdown="1">

**Example: estimating accuracy from samples**

The model answers the discount prompt with A, B or C with probabilities $$(0.5,0.3,0.2)$$, and only A is correct, so its true accuracy is $$0.5$$. Estimate it from $$10$$, $$100$$ and $$1{,}000$$ samples.

</div>

*In code:*

```python
rng = np.random.default_rng(0)
pi = np.array([0.5, 0.3, 0.2])     # P(answer A, B, C)
r = np.array([1.0, 0.0, 0.0])      # reward: A is correct
for n in [10, 100, 1000]:
    a = rng.choice(3, size=n, p=pi)            # n samples
    est, se = r[a].mean(), r[a].std() / np.sqrt(n)
    print(f"n={n:4d}: accuracy {est:.3f} +- {se:.3f}")
# gradient of E[r] w.r.t. the logits: exact vs samples
exact = pi * (r - pi @ r)
a = rng.choice(3, size=100000, p=pi)
score = np.eye(3)[a] - pi          # grad log pi(a)
print("exact:   ", np.round(exact, 3))
print("sampled: ", np.round((r[a, None] * score).mean(0), 3))
```

*Output:*

```
n=  10: accuracy 0.300 +- 0.145
n= 100: accuracy 0.460 +- 0.050
n=1000: accuracy 0.487 +- 0.016
exact:    [ 0.25 -0.15 -0.1 ]
sampled:  [ 0.251 -0.15  -0.1  ]
```

With $$10$$ samples the estimate is $$0.3$$, two standard errors from the truth; that is how noisy a group of a few samples is. Comparing two models, or two training runs, needs enough samples that the difference is larger than this noise.

## From samples to a gradient: the log-derivative trick

Training needs the gradient of an expectation, $$\grad\E_{\bm a\sim\pit}[f(\bm a)]$$, and the samples themselves depend on $$\theta$$. One line of calculus moves the gradient inside. Since $$\grad\pit=\pit\,\grad\log\pit$$,

$$
\grad\E_{\bm a\sim\pit}[f(\bm a)]=\sum_{\bm a}f(\bm a)\,\grad\pit(\bm a)=\E_{\bm a\sim\pit}\big[f(\bm a)\,\grad\log\pit(\bm a)\big]. \label{eq:log-derivative}
$$

The right side is again an expectation under the model, so it too can be estimated by averaging over samples: score each sample by $$f$$ and weight the gradient of its log-probability, which by [equation (2) in the next-token model](next-token#eq:seq-prob) is a sum over its tokens. For a softmax with logits $$z$$, $$\nabla_z\log\pi(a)=e_a-\pi$$, the one-hot vector of $$a$$ minus the probabilities. The second half of the snippet above checks [](#eq:log-derivative) on the three answers: the average over samples matches the exact gradient. This identity is the policy gradient; later chapters develop it, and most of this site is about making its estimate less noisy and its steps safe.

<div class="keyidea" markdown="1">

**Key idea**

Expectations under the model are estimated by averaging over its samples, with noise that shrinks as $$1/\sqrt n$$. The log-derivative trick, $$\grad\E[f]=\E[f\,\grad\log\pit]$$, turns the gradient of an expectation into another expectation, estimated the same way. It is the starting point of every policy-gradient method.

</div>
