---
layout: "section"
lang: "en"
title: "Importance sampling for a whole response"
slug: "is-revisited"
permalink: "/is-revisited"
---

We have met the importance ratio twice: to [evaluate a policy from logged data](many-prompts#evaluating-one-policy-with-anothers-samples), and to [reuse a batch for several PPO steps](ppo-clip#several-passes-per-batch). Both times the action was a single choice. Here the action is a whole response, written token by token.

## Two policies

Throughout this chapter two policies play different roles.

-   **The behavior policy** $$\pi_b$$ produced the samples. In a language-model system it is the inference engine (vLLM, SGLang) running some version of the weights.
-   **The target policy** $$\pi$$ is the one whose gradient we want: the current weights, as computed by the training engine.

Every method in [Policy gradients](pg-many-steps) assumed $$\pi_b=\pi$$. When they differ, an average over samples from $$\pi_b$$ estimates the wrong expectation. The importance ratio fixes that. For any function $$f$$ of an action,

$$
\E_{a\sim\pi}[f(a)]=\sum_a\pi(a)f(a)=\sum_a\pi_b(a)\frac{\pi(a)}{\pi_b(a)}f(a)=\E_{a\sim\pi_b}\Big[\frac{\pi(a)}{\pi_b(a)}f(a)\Big], \label{eq:is-identity}
$$

provided $$\pi_b(a)>0$$ wherever $$\pi(a)f(a)\ne0$$. The weight $$\rho(a)=\pi(a)/\pi_b(a)$$ makes actions that $$\pi_b$$ over-samples count less and actions it under-samples count more. On average it equals $$1$$: $$\E_{\pi_b}[\rho]=\sum_a\pi(a)=1$$.

## The weight of a whole response

A response $$\bm a=(a_0,\dots,a_{T-1})$$ has probability $$\pi(\bm a\given s_0)=\prod_t\pi(a_t\given s_t)$$ ([the next-token model](next-token#eq:seq-prob)), and the same for $$\pi_b$$. So its weight is a product of per-token ratios:

$$
\rho(\bm a)=\frac{\pi(\bm a\given s_0)}{\pi_b(\bm a\given s_0)}=\prod_{t=0}^{T-1}\rho_t,\qquad
\rho_t=\frac{\pi(a_t\given s_t)}{\pi_b(a_t\given s_t)}. \label{eq:seq-ratio}
$$

This is exact: $$\E_{\pi_b}[\rho(\bm a)R(s_0,\bm a)]=\E_\pi[R(s_0,\bm a)]$$. The trouble is its variance.

<div class="derivation" markdown="1">

**Step by step: the variance of a product of ratios**

1. **One token.** $$\E_{\pi_b}[\rho_t^2]=\sum_a\pi_b(a)\frac{\pi(a)^2}{\pi_b(a)^2}=\sum_a\frac{\pi(a)^2}{\pi_b(a)}$$. Call it $$m$$. Since $$\E_{\pi_b}[\rho_t]=1$$, $$\mathrm{Var}[\rho_t]=m-1\ge0$$, with equality only when $$\pi=\pi_b$$.
2. **A product of independent factors.** Suppose for simplicity that every position has the same $$\pi$$ and $$\pi_b$$, and the tokens are drawn independently. The mean of a product of independent factors is the product of their means, so $$\E_{\pi_b}[\rho(\bm a)^2]=\prod_t\E_{\pi_b}[\rho_t^2]=m^T$$.
3. **Exponential growth.** So $$\mathrm{Var}[\rho(\bm a)]=m^T-1$$. Write $$m=1+v$$ with a small per-token variance $$v$$. Then $$m^T=e^{T\ln(1+v)}\approx e^{Tv}$$: the variance grows exponentially in $$Tv$$.

</div>

<div class="example" markdown="1">

**Example: a small mismatch over a long response**

At every position the sampler gives two candidate tokens probabilities $$\pi_b=(0.60,0.40)$$ and the trainer gives $$\pi=(0.62,0.38)$$, a mismatch of two percentage points.

**One token.** $$m=\frac{0.62^2}{0.60}+\frac{0.38^2}{0.40}=1.0017$$, so $$\mathrm{Var}[\rho_t]=0.0017$$: each ratio is within a few percent of $$1$$.

**A whole response:**

| length $$T$$                         |  $$10$$   | $$100$$  | $$1{,}000$$ |
|:-------------------------------------|:---------:|:--------:|:-----------:|
| $$\mathrm{Var}[\rho(\bm a)]=m^T-1$$  | $$0.017$$ | $$0.18$$ |   $$4.3$$   |

At $$1{,}000$$ tokens, a short reasoning trace, the weight still averages $$1$$ but has standard deviation above $$2$$. Simulating $$20{,}000$$ responses (below), the largest weight is $$79$$ and most weights are well below $$1$$: a few responses carry the whole estimate.

</div>

*In code:*

```python
pb = np.array([0.60, 0.40])   # sampler's probabilities
pi = np.array([0.62, 0.38])   # trainer's probabilities
m = (pi**2 / pb).sum()        # E[rho^2] for one token
print(f"one token: Var[rho] = {m - 1:.4f}")
for T in [10, 100, 1000]:     # product of T ratios
    print(f"T={T:4d}: Var[prod rho] = {m**T - 1:.3f}")
rng = np.random.default_rng(0)
a = rng.random((20000, 1000)) < pb[1]   # True = token 1
w = np.exp(np.log(np.where(a, pi[1]/pb[1],
                           pi[0]/pb[0])).sum(1))
for c in [None, 2.0]:
    v = w if c is None else np.minimum(w, c)
    print(f"cap={c}: mean={v.mean():.3f} "
          f"std={v.std():.3f} max={v.max():.1f}")
```

*Output:*

```
one token: Var[rho] = 0.0017
T=  10: Var[prod rho] = 0.017
T= 100: Var[prod rho] = 0.181
T=1000: Var[prod rho] = 4.287
cap=None: mean=1.009 std=2.123 max=79.0
cap=2.0: mean=0.693 std=0.650 max=2.0
```

(The capped line is used on the [next page](truncated-is).)

## Per-token ratios

The policy gradient does not need the weight of the whole response. By [the basic policy gradient](pg-derive#thm:pg) it is a sum over tokens, $$\sum_t\grad\log\pi(a_t\given s_t)\,\hat A_t$$. The exact off-policy version of term $$t$$ needs two corrections:

-   **one for the state** $$s_t$$, which $$\pi_b$$ reached with probability $$\pi_b(a_0,\dots,a_{t-1}\given s_0)$$ instead of $$\pi$$'s. It is the product of the ratios of all earlier tokens, so it has the same exponential variance;
-   **one for the action** $$a_t$$: the single ratio $$\rho_t$$.

Every practical method drops the state correction and keeps only the action's ratio:

$$
\hat g=\frac1{\vert \mathcal D\vert }\sum_{\bm a\in\mathcal D}\sum_{t}\rho_t\,\grad\log\pi(a_t\given s_t)\,\hat A_t. \label{eq:per-token-is}
$$

Since $$\rho_t\grad\log\pi(a_t\given s_t)=\grad\pi(a_t\given s_t)/\pi_b(a_t\given s_t)$$, this is the gradient of PPO's [surrogate](step-size#eq:surrogate) with $$\pi_b$$ as the old policy. The surrogate agrees with the true objective to first order, and its error grows with the distance between $$\pi$$ and $$\pi_b$$. So [](#eq:per-token-is) is biased, but its bias is small when $$\pi_b$$ is close to $$\pi$$, and its variance does not compound with length.

<div class="keyidea" markdown="1">

**Key idea**

A response's importance weight is a product of one ratio per token, and its variance grows exponentially with length. Language-model methods use one ratio per token and accept a small bias, controlled by keeping the sampler close to the trainer.

</div>

**The vanilla method.** Weight each token's term by its own ratio $$\pi(a_t\given s_t)/\pi_b(a_t\given s_t)$$, as in PPO.

**Its limits.** A single per-token ratio can still be large: a token that the sampler almost never writes and the trainer likes gets a big weight. The next page caps the ratios.
