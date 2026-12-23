---
layout: "section"
lang: "en"
title: "Forward versus reverse KL"
slug: "forward-reverse-kl"
permalink: "/forward-reverse-kl"
---

We have now met the KL divergence twice: SFT minimizes $$\KL(\pi_D\,\Vert\,\pit)$$ ([SFT is forward-KL minimization](sft#what-sft-learns-the-demonstrator)), and [the RL objective](kl-objective#eq:kl-rl) penalizes $$\KL(\pit\,\Vert\,\pi_{\text{ref}})$$. The model is in the second slot in the first case and in the first slot in the second. This page explains why that difference matters.

## What each direction punishes

Let $$p$$ be a target distribution and $$q$$ the model we fit to it, both over the same set of answers $$a$$ ([the definition of KL](entropy-kl#definitions)):

$$
\underbrace{\KL(p\,\Vert\,q)=\sum_ap(a)\log\frac{p(a)}{q(a)}}_{\text{forward: averaged under the target }p},
\qquad
\underbrace{\KL(q\,\Vert\,p)=\sum_aq(a)\log\frac{q(a)}{p(a)}}_{\text{reverse: averaged under the model }q}.
$$

Both are zero when $$q=p$$ and positive otherwise. They differ in which distribution weights each term.

-   **Forward** $$\KL(p\,\Vert\,q)$$: a term is large when $$p(a)$$ is large but $$q(a)$$ is small. Where $$p(a)\approx0$$ the term vanishes, so extra mass there costs almost nothing. The model must *cover every answer the target uses*: forward KL is **mass-covering**.
-   **Reverse** $$\KL(q\,\Vert\,p)$$: a term is large when $$q(a)$$ is large but $$p(a)$$ is small. Where $$q(a)\approx0$$ the term vanishes, so ignoring part of the target costs almost nothing. The model must *put mass only where the target is high*: reverse KL is **mode-seeking**.

<div class="example" markdown="1">

**Example: one target, two models**

A target has two good answers and one bad one: $$p=(0.495,\ 0.01,\ 0.495)$$. The model must choose between committing to one good answer, $$q_1=(0.98,\ 0.01,\ 0.01)$$, and spreading out, $$q_2=(0.34,\ 0.32,\ 0.34)$$.

| | forward $$\KL(p\,\Vert\,q)$$ | reverse $$\KL(q\,\Vert\,p)$$ |
|:--|:--:|:--:|
| $$q_1$$, commits | $$1.59$$ | $$\mathbf{0.63}$$ |
| $$q_2$$, spreads | $$\mathbf{0.34}$$ | $$0.85$$ |

Forward KL prefers $$q_2$$: $$q_1$$ almost ignores the third answer, where $$p=0.495$$. Reverse KL prefers $$q_1$$: $$q_2$$ puts $$0.32$$ on the answer the target considers bad.

</div>

## Where each one appears

-   **SFT is forward KL.** The model must cover every demonstration, including the mediocre ones. In the running example the demonstrators wrote A, B and C in the mix $$(0.5,0.3,0.2)$$, so SFT copies that mix and stays at accuracy $$0.5$$.
-   **The RL objective is reverse KL.** [The next page](kl-optimum) shows that the whole objective equals $$-\beta\,\KL(\pit\,\Vert\,\pi^\star)$$ plus a constant, for a target $$\pi^\star$$ that favors high-reward answers. Maximizing the objective therefore minimizes a reverse KL: the policy concentrates on high-reward answers and lets low-reward ones go. This is why RL can exceed the demonstrations, and also why it tends to lose variety.
-   **The penalty $$\KL(\pit\,\Vert\,\pi_{\text{ref}})$$ is reverse too.** It lets the policy drop answers the reference likes, at a finite price: always giving one of two equally likely good answers costs $$\ln2\approx0.69$$ nats. But it heavily punishes mass where $$\pi_{\text{ref}}$$ is near zero. So the penalty stops the policy from *inventing* text the reference would never write; it does not stop it from *narrowing down*.

## Why each method gets its direction

A KL is an average under its first distribution, and in practice an average can only be estimated from samples of that distribution. So the direction is largely decided by *what we can sample from*.

-   **SFT samples from the demonstrator.** The data are samples from $$\pi_D$$, so SFT gets the KL with $$\pi_D$$ first. As [the SFT page](sft#what-sft-learns-the-demonstrator) showed, minimizing it means maximizing the average log-probability of the demonstrations: we never need the demonstrator's probabilities, only its samples.
-   **RL samples from the policy.** The responses come from $$\pit$$, so the penalty is written with $$\pit$$ first: $$\KL(\pit\,\Vert\,\pi_{\text{ref}})=\E_{\pit}\big[\log\pit-\log\pi_{\text{ref}}\big]$$, an average over the policy's own samples. It needs the reference's probability of each sampled token, which one forward pass of the reference provides.

The other directions are possible but expensive: estimating $$\KL(\pi_{\text{ref}}\,\Vert\,\pit)$$ from the policy's samples needs an [importance weight](many-prompts#evaluating-one-policy-with-anothers-samples) $$\pi_{\text{ref}}/\pit$$ on each sample, which is noisy when the two differ.

{% include practice.html notebook="kl_penalty" exercise="1" functions="forward_reverse_kl" %}

<div class="keyidea" markdown="1">

**Key idea**

Forward KL means "do not miss anything the target does": SFT copies every demonstration. Reverse KL means "do not go anywhere the target does not": RL commits to the best answers the reference already produces.

</div>

**Its limits.** Mode-seeking is a double-edged property: the same pressure that concentrates the policy on correct answers also removes variety, which later exploration needs. The next page computes exactly where the objective ends up.
