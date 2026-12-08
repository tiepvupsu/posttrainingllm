---
layout: "section"
lang: "en"
title: "Bias and variance of an estimate"
slug: "bias-variance"
permalink: "/bias-variance"
---

## Estimators

We often want a number we cannot compute exactly, such as a model's accuracy on a prompt, and estimate it from samples instead. An *estimator* is the rule that turns the samples into the estimate. Write $$\mu$$ for the true value and $$\hat\mu$$ for the estimate. The samples are random, so $$\hat\mu$$ is random too: run the same rule on a new batch of samples and it gives a different number.

The plain average of $$n$$ samples, $$\hat\mu=\frac1n\sum_{i=1}^nX_i$$, is one estimator. It is not the only one, and not always the best.

## Bias, variance and the error

Two numbers describe how an estimator behaves over many batches of samples.

-   Its **bias**, $$\E[\hat\mu]-\mu$$, is how far it is off on average. An estimator with bias $$0$$ is *unbiased*.

-   Its **variance**, $$\Var(\hat\mu)=\E\big[(\hat\mu-\E[\hat\mu])^2\big]$$, is how much it swings from one batch to the next.

What we care about in the end is how far the estimate typically lands from the truth. The *mean squared error* measures that, and it is exactly the two added together:

$$
\mathrm{MSE}(\hat\mu)=\E\big[(\hat\mu-\mu)^2\big]=\big(\E[\hat\mu]-\mu\big)^2+\Var(\hat\mu) . \label{eq:bias-variance}
$$

<div class="derivation" markdown="1">

**Step by step: the error is squared bias plus variance**

1. **Split the error.** Write $$m=\E[\hat\mu]$$. Then $$\hat\mu-\mu=(\hat\mu-m)+(m-\mu)$$: the swing around the estimator's own average, plus the bias.
2. **Square.** $$(\hat\mu-\mu)^2=(\hat\mu-m)^2+2(\hat\mu-m)(m-\mu)+(m-\mu)^2$$.
3. **Take the expectation.** The first term averages to $$\Var(\hat\mu)$$. In the middle term $$m-\mu$$ is a fixed number and $$\E[\hat\mu-m]=0$$, so it averages to $$0$$. The last term is a fixed number, the squared bias.

</div>

For the plain average the bias is $$0$$ and the variance is $$\sigma^2/n$$, where $$\sigma^2$$ is the variance of one sample ([the law of large numbers](monte-carlo#the-law-of-large-numbers)). To bring its error down to $$\varepsilon^2$$ takes about $$n\approx\sigma^2/\varepsilon^2$$ samples. So **an estimator with half the variance needs half the samples for the same accuracy.** For a language model each sample is a full generation, so halving the samples halves the compute.

## Trading a little bias for less variance

An unbiased estimator is not always the most accurate one. A biased estimator with much lower variance can have a smaller error.

<div class="example" markdown="1">

**Example: a pass rate from four samples**

The model answers the discount prompt (“A shirt costs $20 after a 20% discount. What was the original price?”) correctly with probability $$p$$. We draw $$n=4$$ responses, and $$c$$ of them are correct. Two estimators of $$p$$:

-   **Plain:** $$c/4$$. Unbiased; its variance is $$p(1-p)/4$$.

-   **Add-one:** $$(c+1)/6$$, as if we had also seen one right and one wrong answer. It is pulled toward $$0.5$$, so it is biased: its average is $$(4p+1)/6$$, a bias of $$(1-2p)/6$$. But it swings less: its variance is $$4p(1-p)/36$$.

The error column is [](#eq:bias-variance), squared bias plus variance.

| true $$p$$ | plain: bias | variance | error | add-one: bias | variance | error |
|---|---|---|---|---|---|---|
| $$0.5$$ | $$0$$ | $$0.0625$$ | $$0.0625$$ | $$0$$ | $$0.028$$ | $$0.028$$ |
| $$0.2$$ | $$0$$ | $$0.040$$ | $$0.040$$ | $$0.10$$ | $$0.018$$ | $$0.028$$ |
| $$0.05$$ | $$0$$ | $$0.012$$ | $$0.012$$ | $$0.15$$ | $$0.005$$ | $$0.028$$ |

For $$p=0.5$$ and $$p=0.2$$ the biased estimate has the smaller error; at $$p=0.5$$ the plain average would need $$9$$ samples instead of $$4$$ to match it. For $$p=0.05$$ the bias dominates and the plain average wins. A bias is worth accepting only where it is small next to the variance it removes.

</div>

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

This trade-off comes back throughout reinforcement learning. Some techniques lower the variance of a training signal without adding bias; others accept a small, controlled bias for a large cut in variance. Both kinds exist for the same reason: every sample costs a generation, and an estimator that needs fewer of them trains faster.

<div class="keyidea" markdown="1">

**Key idea**

An estimate from samples is random. Its error is squared bias plus variance. Unbiased is not the same as accurate: a little bias can be worth a large cut in variance, and halving the variance halves the samples needed.

</div>
