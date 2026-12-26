---
layout: "section"
lang: "en"
title: "Bias and variance of an estimate"
slug: "bias-variance"
permalink: "/bias-variance"
---

## Estimators

The previous page estimated a model's accuracy by averaging over its sampled responses. More generally, we often want a number we cannot compute exactly, and we have to estimate it from samples instead. The rule that turns the samples into the estimate is called an *estimator*. Throughout this page, $$\mu$$ is the true value and $$\hat\mu$$ is the estimate. Because the samples are random, $$\hat\mu$$ is random too: if we run the same rule on a new batch of samples, it gives a different number.

The plain average of $$n$$ samples, $$\hat\mu=\frac1n\sum_{i=1}^nX_i$$, is the estimator we have used so far. However, it is not the only one, and, as this page shows, not always the best. To compare estimators, we first need a way to measure how good one is.

## Bias, variance and the error

Since $$\hat\mu$$ changes from batch to batch, we judge an estimator by how it behaves over many batches. Two numbers describe this behavior:

-   Its **bias**, $$\E[\hat\mu]-\mu$$, is how far off it is on average. An estimator whose bias is $$0$$ is called *unbiased*.

-   Its **variance**, $$\Var(\hat\mu)=\E\big[(\hat\mu-\E[\hat\mu])^2\big]$$, is how much it swings around its own average from one batch to the next.

In the end, however, what we care about is how far a single estimate typically lands from the truth. The *mean squared error* (MSE) measures exactly that, and, conveniently, it splits into the two numbers above:

$$
\mathrm{MSE}(\hat\mu)=\E\big[(\hat\mu-\mu)^2\big]=\big(\E[\hat\mu]-\mu\big)^2+\Var(\hat\mu) . \label{eq:bias-variance}
$$

<div class="derivation" markdown="1">

**Step by step: the error is squared bias plus variance**

1. **Split the error.** Write $$m=\E[\hat\mu]$$. The error is the swing around the estimator's own average, plus the bias:

   $$
   \hat\mu-\mu=(\hat\mu-m)+(m-\mu).
   $$

2. **Square.**

   $$
   (\hat\mu-\mu)^2=(\hat\mu-m)^2+2(\hat\mu-m)(m-\mu)+(m-\mu)^2.
   $$

3. **Take the expectation.** The first term averages to $$\Var(\hat\mu)$$. In the middle term $$m-\mu$$ is a fixed number and $$\E[\hat\mu-m]=0$$, so it averages to $$0$$. The last term is a fixed number, the squared bias:

   $$
   \E\big[(\hat\mu-\mu)^2\big]=\Var(\hat\mu)+(m-\mu)^2.
   $$

</div>

This split tells us where the error comes from. For the plain average, the bias is $$0$$ and the variance is $$\sigma^2/n$$, where $$\sigma^2$$ is the variance of a single sample ([the law of large numbers](monte-carlo#the-law-of-large-numbers)). Its error is therefore all variance, and bringing it down to $$\varepsilon^2$$ takes about $$n\approx\sigma^2/\varepsilon^2$$ samples. In other words, **an estimator with half the variance needs half as many samples for the same accuracy.** This matters especially for language models: each sample is a full expensive generation, so halving the samples halves the compute.

## Trading a little bias for less variance

So far, lowering the error has meant lowering the variance. The split above, however, also suggests a less obvious option. Since the error is the sum of the squared bias and the variance, an unbiased estimator is not always the most accurate one: a biased estimator can still have a smaller error, as long as the variance it removes outweighs the squared bias it adds. The following example shows when this happens.

<div class="example" markdown="1">

**Example: a pass rate from four samples**

Suppose the model answers the discount prompt of the [running example](next-token#running-example) correctly with probability $$p$$. We draw $$n=4$$ responses, and $$c$$ of them are correct. The count $$c$$ has average $$\E[c]=4p$$ and variance $$\Var(c)=4p(1-p)$$: each of the $$4$$ responses is correct with probability $$p$$, independently, and the variance of one such yes/no outcome is $$p(1-p)$$. Here are two ways to estimate $$p$$ from $$c$$:

-   **Plain:** $$c/4$$, the fraction correct. Its average is $$4p/4=p$$, so it is unbiased. Its variance is $$\Var(c)/4^2=p(1-p)/4$$.

-   **Add-one:** $$(c+1)/6$$. This pretends we saw two extra responses, one right and one wrong, so there are $$c+1$$ correct answers out of $$6$$. The extra pair pulls every estimate toward $$1/2$$:
    -   Its average is $$(4p+1)/6$$, which differs from $$p$$, so it is biased. The bias is $$(4p+1)/6-p=(1-2p)/6$$: positive when $$p<0.5$$, zero at $$p=0.5$$.
    -   Its variance is $$\Var(c)/6^2=4p(1-p)/36$$. Dividing by $$6$$ instead of $$4$$ shrinks the swings, so this is $$4/9$$ of the plain average's variance, less than half.

This is a classic estimator, *Laplace's rule of succession*. It is useful when samples are few: after $$4$$ failures in $$4$$ samples, the plain estimate says the prompt is never solved, while add-one gives $$1/6$$.

The table compares the two at three values of $$p$$. In each case, the error is [](#eq:bias-variance): the squared bias plus the variance.

| true $$p$$ | plain: bias | variance | error | add-one: bias | variance | error |
|---|---|---|---|---|---|---|
| $$0.5$$ | $$0$$ | $$0.0625$$ | $$0.0625$$ | $$0$$ | $$0.028$$ | $$0.028$$ |
| $$0.2$$ | $$0$$ | $$0.040$$ | $$0.040$$ | $$0.10$$ | $$0.018$$ | $$0.028$$ |
| $$0.05$$ | $$0$$ | $$0.012$$ | $$0.012$$ | $$0.15$$ | $$0.005$$ | $$0.028$$ |

When $$p=0.5$$ or $$p=0.2$$, the biased estimate has the smaller error; at $$p=0.5$$, in fact, the plain average would need $$9$$ samples instead of $$4$$ to match it. When $$p=0.05$$, on the other hand, the bias is large compared with the variance it removes, so the plain average wins. In short, a bias is worth accepting only when it is small compared with the variance it removes.

</div>

The code below reproduces the two error columns of the table.

*In code:*

```python
n = 4
for p in [0.5, 0.2, 0.05]:
    var_plain = p * (1 - p) / n
    bias_add1 = (n * p + 1) / (n + 2) - p
    var_add1 = n * p * (1 - p) / (n + 2) ** 2
    print(f"p={p}: plain {var_plain:.3f}, "
          f"add-one {bias_add1**2 + var_add1:.3f}")
```

*Output:*

```
p=0.5: plain 0.062, add-one 0.028
p=0.2: plain 0.040, add-one 0.028
p=0.05: plain 0.012, add-one 0.028
```

Although this example is small, the same trade-off comes back throughout reinforcement learning, as later chapters show. Some techniques lower the variance of a training signal without adding any bias; others, by contrast, accept a small, controlled bias in exchange for a large cut in variance. Both kinds exist for the same reason: every sample costs a full generation, so an estimator that needs fewer samples trains faster.
