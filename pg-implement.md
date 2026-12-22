---
layout: "section"
lang: "en"
title: "From the theorem to code"
slug: "pg-implement"
permalink: "/pg-implement"
---

[The policy gradient](pg-derive#thm:pg) is an expectation over trajectories. To use it we estimate it from samples and hand it to an autodiff framework such as PyTorch.

## The sample estimate

Run the policy $$\pit$$ to collect a batch $$\mathcal D=\{\tau_i\}_{i=1}^{N}$$ of trajectories, and replace the expectation by the batch average:

$$
\hat g=\frac{1}{N}\sum_{\tau\in\mathcal D}\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t)\,R(\tau). \label{eq:pg-estimate}
$$

Its average over batches is the true gradient, so $$\hat g$$ is unbiased.

## The surrogate loss

We do not code $$\hat g$$ directly. We build a scalar whose gradient is $$-\hat g$$, and let backpropagation compute it:

$$
\mathcal L(\theta)=-\frac{1}{N}\sum_{\tau\in\mathcal D}\sum_{t}\log\pit(a_t\given s_t)\,R(\tau),
\qquad\grad\mathcal L=-\hat g, \label{eq:pg-loss}
$$

where $$R(\tau)$$ is treated as a constant. Minimizing $$\mathcal L$$ with any optimizer climbs $$J$$.

<div class="derivation" markdown="1">

**Step by step: why the surrogate has the right gradient**

1. **The weight is a constant.** $$R(\tau)$$ was computed from sampled rewards. It does not depend on $$\theta$$; in code it is a tensor with no gradient history.
2. **Differentiate one term.** $$\grad\big[-\log\pit(a_t\given s_t)\,R(\tau)\big]=-R(\tau)\,\grad\log\pit(a_t\given s_t)$$.
3. **Sum and average.** Summing over $$t$$ and averaging over the batch gives $$\grad\mathcal L=-\hat g$$.

</div>

The same trick, "multiply the log-probability by a constant weight and backpropagate", implements every policy gradient on this site; only the weight changes. Compare the [SFT loss](sft#eq:sft): it is this surrogate with weight $$1$$ on the tokens of a demonstration. A policy gradient is SFT on the model's own samples, each weighted by how good it was.

## A batch of four

<div class="example" markdown="1">

**Example: the surrogate on the discount prompt**

Use the two-decision discount prompt ([running example](values#credit-per-token)): "divide" ($$0.6$$) or "multiply" ($$0.4$$); after "divide", "$25" ($$5/6$$) or "$24" ($$1/6$$); after "multiply", always "$24". Reward $$1$$ for "$25". A batch of four responses:

| response      | $$R(\tau)$$ | $$\sum_t\log\pit(a_t\given s_t)$$ | term in $$\mathcal L$$ |
|:--------------|:-----------:|:---------------------------------:|:----------------------:|
| divide, $25   |    $$1$$    |   $$\ln0.6+\ln\frac56=-0.693$$    |       $$+0.173$$       |
| divide, $25   |    $$1$$    |            $$-0.693$$             |       $$+0.173$$       |
| divide, $24   |    $$0$$    |   $$\ln0.6+\ln\frac16=-2.303$$    |         $$0$$          |
| multiply, $24 |    $$0$$    |         $$\ln0.4=-0.916$$         |         $$0$$          |

Each term is $$-R\cdot(\text{log-prob})/4$$, so $$\mathcal L=0.347$$.

**The gradient.** Only the two passing responses contribute. With softmax logits the score of a choice is $$e_a-\pit$$ ([softmax score](policy-gradient#eq:softmax-score)). For the first decision, "divide" has score $$(1,0)-(0.6,0.4)=(0.4,-0.4)$$; two of four responses carry it with weight $$1$$, so $$-\grad\mathcal L=\frac24(0.4,-0.4)=(0.2,-0.2)$$. For the second, "$25" has score $$(\frac16,-\frac16)$$, giving $$(0.083,-0.083)$$. Both raise the probability of the passing path. The failing responses contribute nothing, because their weight is $$R=0$$.

**The value of $$\mathcal L$$ means nothing.** Suppose the step works and the next batch has three passes. Its $$\mathcal L$$ is about $$3(0.693)/4=0.52$$, *higher* than before, although the policy improved.

</div>

*In code:*

```python
# logits of the first decision (divide, multiply)
# and of the second, after "divide" ($25, $24)
l1 = torch.log(torch.tensor([0.6, 0.4])).requires_grad_()
l2 = torch.log(torch.tensor([5/6, 1/6])).requires_grad_()
batch = [([0, 0], 1.0), ([0, 0], 1.0),   # divide, $25
         ([0, 1], 0.0),                  # divide, $24
         ([1], 0.0)]                     # multiply, $24
loss = 0.0
for acts, R in batch:
    logp = torch.log_softmax(l1, 0)[acts[0]]
    if len(acts) > 1:
        logp = logp + torch.log_softmax(l2, 0)[acts[1]]
    loss = loss - R * logp / len(batch)   # R is a constant
loss.backward()
print(f"L = {loss.item():.3f}")
print("-grad, first decision: ", (-l1.grad).numpy().round(3))
print("-grad, second decision:", (-l2.grad).numpy().round(3))
```

*Output:*

```
L = 0.347
-grad, first decision:  [ 0.2 -0.2]
-grad, second decision: [ 0.083 -0.083]
```

<div class="pitfall" markdown="1">

**Pitfall: the surrogate is not a loss**

$$\mathcal L$$ is not a loss in the supervised sense. Its value depends on data sampled from the current policy, so it has no meaning across iterations: it can go up while the policy improves, and driving it down on one fixed batch overfits that batch. Only its gradient at the current $$\theta$$ means anything. Monitor the average return instead.

</div>

<div class="keyidea" markdown="1">

**Key idea**

A policy gradient is implemented as $$-\sum_t w_t\log\pit(a_t\given s_t)$$ with constant weights $$w_t$$, averaged over the batch. Backpropagation does the rest. Every method on this site changes only $$w_t$$.

</div>

**The vanilla method.** Sample a batch, compute $$\mathcal L$$ with $$w_t=R(\tau)$$, take one optimizer step, and sample a new batch.

**Its limits.** With $$w_t=R(\tau)$$ the estimate is noisy, and failing responses with $$R=0$$ teach nothing. The next page proves the lemma that lets us choose better weights.
