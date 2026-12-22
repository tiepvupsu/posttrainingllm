---
layout: "section"
lang: "en"
title: "Where the objective ends up"
slug: "kl-optimum"
permalink: "/kl-optimum"
---

[The KL-regularized objective](kl-objective#eq:kl-rl) trades reward against drift from the reference. For a single prompt it has an exact solution, which tells us where training should end up.

## The optimal policy

<div class="theorem theorem-proposition" id="prop:kl-optimum" markdown="1">

**Proposition (Optimal KL-regularized policy)**

For each prompt $$s_0$$, the policy that maximizes $$\E_{\pi}[R]-\beta\,\KL(\pi\,\Vert\,\pi_{\text{ref}})$$ is

$$
\pi^\star(\bm a\given s_0)=\frac{1}{Z(s_0)}\,\pi_{\text{ref}}(\bm a\given s_0)\exp\!\big(R(s_0,\bm a)/\beta\big), \label{eq:pistar}
$$

where $$Z(s_0)=\sum_{\bm a}\pi_{\text{ref}}(\bm a\given s_0)e^{R(s_0,\bm a)/\beta}$$ makes the probabilities add up to one.

</div>
<div class="derivation" markdown="1">

**Step by step: the optimal policy**

Fix $$s_0$$ and drop it from the notation.

1. **Write both terms as one average under $$\pi$$.** $$\E_\pi[R]-\beta\,\E_\pi\big[\log\tfrac{\pi}{\pi_{\text{ref}}}\big]=-\beta\,\E_\pi\big[\log\pi-\log\pi_{\text{ref}}-R/\beta\big]$$.
2. **Fold the reward into the log.** $$\log\pi_{\text{ref}}+R/\beta=\log\big(\pi_{\text{ref}}e^{R/\beta}\big)=\log\big(Z\,\pi^\star\big)$$, using the definition of $$\pi^\star$$.
3. **Split off the constant.** The objective is $$-\beta\,\E_\pi\big[\log\tfrac{\pi}{\pi^\star}\big]+\beta\log Z=-\beta\,\KL(\pi\,\Vert\,\pi^\star)+\beta\log Z$$.
4. **Maximize.** $$\beta\log Z$$ does not depend on $$\pi$$, and a KL is never negative and is zero only when the two distributions are equal. So the maximum is at $$\pi=\pi^\star$$.

</div>

Step 3 is the reverse KL promised on [the previous page](forward-reverse-kl#where-each-one-appears): maximizing the objective is minimizing $$\KL(\pi\,\Vert\,\pi^\star)$$.

## The running example

<div class="example" markdown="1">

**Example: the optimal policy for the discount prompt**

Take $$\pi_{\text{ref}}=(0.5,0.3,0.2)$$ and the answer key's reward $$R=(1,0,0)$$. Each answer's reference probability is multiplied by $$e^{R/\beta}$$, and the results are divided by their sum. For $$\beta=1$$:

| answer | $$\pi_{\text{ref}}$$ | $$R$$ | $$\pi_{\text{ref}}\,e^{R/\beta}$$ | $$\pi^\star$$ (divide by $$Z=1.859$$) |
|:--|:--:|:--:|:--:|:--:|
| A | $$0.5$$ | $$1$$ | $$0.5\,e^1=1.359$$ | $$0.731$$ |
| B | $$0.3$$ | $$0$$ | $$0.3\,e^0=0.300$$ | $$0.161$$ |
| C | $$0.2$$ | $$0$$ | $$0.2\,e^0=0.200$$ | $$0.108$$ |

The same computation for other values of $$\beta$$:

| $$\beta$$ | $$\pi^\star=(A,B,C)$$ | $$\KL(\pi^\star\,\Vert\,\pi_{\text{ref}})$$ |
|:--:|:--:|:--:|
| $$1$$ | $$(0.731,\ 0.161,\ 0.108)$$ | $$0.11$$ |
| $$0.5$$ | $$(0.881,\ 0.072,\ 0.048)$$ | $$0.33$$ |
| $$1/3$$ | $$(0.953,\ 0.028,\ 0.019)$$ | $$0.50$$ |

A smaller $$\beta$$ moves more probability to the correct answer and spends more KL doing it.

</div>

Two properties of [](#eq:pistar) show in the table.

-   **Answers with equal reward keep their ratio.** B and C keep the reference's ratio $$0.3:0.2$$: the reward does not distinguish two wrong answers, so neither does the optimum.
-   **No new answers.** $$\pi^\star$$ is zero wherever $$\pi_{\text{ref}}$$ is zero. It reweights the reference; it cannot invent a response the reference would never write.

{% include practice.html notebook="kl_penalty" exercise="2" functions="kl_optimum" %}

<details markdown="1">
<summary>Show code</summary>

```python
pi_ref = np.array([0.5, 0.3, 0.2])
R = np.array([1.0, 0.0, 0.0])          # answer key
for beta in [1.0, 1/3]:
    w = pi_ref * np.exp(R / beta)      # reweight
    pi_star = w / w.sum()              # divide by Z
    kl = (pi_star * np.log(pi_star / pi_ref)).sum()
    print(f"beta={beta:.2f} pi*={pi_star.round(3)} KL={kl:.2f}")
```

*Output:*

```
beta=1.00 pi*=[0.731 0.161 0.108] KL=0.11
beta=0.33 pi*=[0.953 0.028 0.019] KL=0.50
```

</details>

<div class="keyidea" markdown="1">

**Key idea**

The best policy under a KL penalty is the reference reweighted by $$e^{R/\beta}$$: high-reward responses gain probability, equal-reward responses keep their ratio, and nothing the reference cannot write ever appears.

</div>

**Its limits.** The closed form says where training should end up, not how to get there. For a real model, $$Z(s_0)$$ is a sum over every possible response (about $$150{,}000^{500}$$ terms for $$500$$-token responses), and $$\pi^\star$$ is a formula that scores a response we already have, not a model that writes one. So instead we *train* a network toward $$\pi^\star$$, with gradients estimated from its own samples. The next page starts with the piece that needs estimating: the KL.
