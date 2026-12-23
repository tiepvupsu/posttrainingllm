---
layout: "section"
lang: "en"
title: "Estimating the KL from samples"
slug: "kl-estimators"
permalink: "/kl-estimators"
---

[The closed-form optimum](kl-optimum) cannot be computed for a real model, so we train toward it with the model's own samples. The penalty term $$\KL(\pit\,\Vert\,\pi_{\text{ref}})$$ is a sum over all responses too, so it must also be estimated from samples. This page shows how, and compares the two standard estimators.

## From responses to tokens

The KL between two models over whole responses splits into a sum over tokens ([KL between two models, token by token](entropy-kl#kl-between-two-models-token-by-token)):

$$
\KL\big(\pit(\cdot\given s_0)\,\Vert\,\pi_{\text{ref}}(\cdot\given s_0)\big)
=\E_{\bm a\sim\pit}\Big[\sum_{t}\log\frac{\pit(a_t\given s_t)}{\pi_{\text{ref}}(a_t\given s_t)}\Big]. \label{eq:kl-tokens}
$$

So the KL is estimated by sampling a response from the policy and adding up the per-token log-ratios. That needs one forward pass of the reference on the sampled tokens. A single such estimate can be negative, although the KL itself never is: only the average is guaranteed to be right.

## Two estimators

For one sampled token $$a_t\sim\pit(\cdot\given s_t)$$, write the probability ratio

$$
\rho_t=\frac{\pi_{\text{ref}}(a_t\given s_t)}{\pit(a_t\given s_t)}.
$$

Two estimators of the per-token KL are standard ([Schulman 2020](#ref-schulman2020kl)):

$$
k_1=-\log\rho_t=\log\frac{\pit(a_t\given s_t)}{\pi_{\text{ref}}(a_t\given s_t)},\qquad
k_3=\rho_t-1-\log\rho_t. \label{eq:k1k3}
$$

<div class="derivation" markdown="1">

**Step by step: both estimators are unbiased, and $$k_3$$ is never negative**

Fix a state $$s_t$$ and drop it from the notation. The true per-token KL is $$\sum_a\pit(a)\log\frac{\pit(a)}{\pi_{\text{ref}}(a)}$$.

1. **$$k_1$$ is unbiased.** $$\E_{a\sim\pit}[k_1]=\sum_a\pit(a)\log\frac{\pit(a)}{\pi_{\text{ref}}(a)}$$, which is the KL by definition.
2. **The ratio averages to one.** $$\E_{a\sim\pit}[\rho]=\sum_a\pit(a)\frac{\pi_{\text{ref}}(a)}{\pit(a)}=\sum_a\pi_{\text{ref}}(a)=1$$, so $$\E[\rho-1]=0$$.
3. **$$k_3$$ is unbiased.** $$\E[k_3]=\E[\rho-1]+\E[-\log\rho]=0+\E[k_1]=\KL$$. Adding a term with average zero leaves the average unchanged, the same device as a [baseline](pg-baselines).
4. **$$k_3\ge0$$.** For every $$x>0$$, $$\log x\le x-1$$: the line $$x-1$$ touches $$\log x$$ at $$x=1$$ and lies above it elsewhere. With $$x=\rho$$, $$k_3=\rho-1-\log\rho\ge0$$.

</div>

<div class="example" markdown="1">

**Example: $$k_1$$ and $$k_3$$ on the running example**

Suppose RL has moved the policy to $$\pit=(0.8,0.1,0.1)$$, with $$\pi_{\text{ref}}=(0.5,0.3,0.2)$$. Treat each answer as one sampled step:

| answer | $$\pit$$ | $$\pi_{\text{ref}}$$ | $$\rho$$ | $$k_1$$ | $$k_3$$ |
|:--|:--:|:--:|:--:|:--:|:--:|
| A | $$0.8$$ | $$0.5$$ | $$0.625$$ | $$0.470$$ | $$0.095$$ |
| B | $$0.1$$ | $$0.3$$ | $$3.0$$ | $$-1.099$$ | $$0.901$$ |
| C | $$0.1$$ | $$0.2$$ | $$2.0$$ | $$-0.693$$ | $$0.307$$ |

Averaging under $$\pit$$: $$0.8(0.470)+0.1(-1.099)+0.1(-0.693)=0.197$$ for $$k_1$$, and $$0.8(0.095)+0.1(0.901)+0.1(0.307)=0.197$$ for $$k_3$$. Both equal the true KL, $$0.197$$. But single values differ a lot: $$k_1$$ ranges from $$-1.10$$ to $$0.47$$ (variance $$0.31$$), while $$k_3$$ stays between $$0.10$$ and $$0.90$$ (variance $$0.06$$). Same average, five times less noise.

</div>

{% include practice.html notebook="kl_penalty" exercise="3" functions="kl_estimators" %}

<details markdown="1">
<summary>Show code</summary>

```python
np.set_printoptions(precision=3)
pi = np.array([0.8, 0.1, 0.1])       # policy after RL
pi_ref = np.array([0.5, 0.3, 0.2])
rho = pi_ref / pi
k1 = -np.log(rho)                    # log pi - log pi_ref
k3 = rho - 1 - np.log(rho)
true_kl = (pi * np.log(pi / pi_ref)).sum()
for name, k in [("k1", k1), ("k3", k3)]:
    m = pi @ k; v = pi @ (k - m)**2
    print(f"{name}: values={k} mean={m:.3f} var={v:.2f}")
print(f"true KL = {true_kl:.3f}")
```

*Output:*

```
k1: values=[ 0.47  -1.099 -0.693] mean=0.197 var=0.31
k3: values=[0.095 0.901 0.307] mean=0.197 var=0.06
true KL = 0.197
```

</details>

Why is $$k_3$$ less noisy? When the two policies are close, $$\rho\approx1$$. Then $$k_1=-\log\rho\approx-(\rho-1)$$ swings positive and negative with every sample, while $$k_3=\rho-1-\log\rho\approx\tfrac12(\rho-1)^2$$ is small and positive. Adding $$\rho-1$$ cancels the first-order noise.

<div class="keyidea" markdown="1">

**Key idea**

The KL to the reference is estimated from the policy's own samples, one log-ratio per token. $$k_1$$ is the plain log-ratio; $$k_3$$ adds a zero-mean term that makes every estimate non-negative and much less noisy.

</div>

**Its limits.** A low-variance estimate of the KL's *value* is not the same as a correct estimate of its *gradient*, which is what training needs. [The basic RL loop](basic-loop#kl-in-reward) shows that $$k_1$$, placed in the reward, gives the right gradient, while $$k_3$$ there does not.

## References

Schulman, John. 2020. "Approximating KL Divergence." Blog post, joschu.net/blog/kl-approx.html.
{: #ref-schulman2020kl .csl-entry}
