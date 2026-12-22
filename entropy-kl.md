---
layout: "section"
lang: "en"
title: "Entropy, cross-entropy, and KL"
slug: "entropy-kl"
permalink: "/entropy-kl"
---

Training pulls a model’s next-token distribution toward the data, and RL later keeps the model from drifting too far from where it started. Both need a way to say how spread out a distribution is and how far apart two distributions are. This page defines the three quantities that do it.

## Definitions

For two distributions $$p$$ and $$q$$ over the same set (here, the vocabulary), the three quantities below use natural logarithms, so they are measured in *nats* (with $$\log_2$$ they would be in bits):

-   **Entropy** $$H(p)=-\sum_ap(a)\log p(a)$$ measures spread. It is $$0$$ when $$p$$ puts all its mass on one token and $$\log\vert \mathcal V\vert $$, its maximum, when $$p$$ is uniform. The entropy of $$\pit(\cdot\given s_t)$$ says how varied the model’s next token is at that point.

-   **Cross-entropy** $$\mathrm{CE}(p,q)=-\sum_ap(a)\log q(a)$$ is the average of $$-\log q(a)$$ over draws $$a\sim p$$: how surprised $$q$$ is, on average, by data that come from $$p$$. When $$p$$ is the data and $$q$$ the model, it is the model’s average negative log-probability on the data, the usual training loss.

-   **KL divergence** $$\KL(p\,\|\,q)=\sum_ap(a)\log\frac{p(a)}{q(a)}$$ measures how different a distribution $$q$$ is from a distribution $$p$$. It is never negative, and it is $$0$$ only when $$p=q$$. It is the cross-entropy minus the entropy, $$\KL(p\,\|\,q)=\mathrm{CE}(p,q)-H(p)$$: how much worse we do when we predict data from $$p$$ using $$q$$ instead of $$p$$ itself.

<div class="derivation" markdown="1">

**Step by step: why KL is nonnegative**

1. **A fact about the logarithm.** For every $$x>0$$, $$\log x\le x-1$$, with equality only at $$x=1$$: the line $$x-1$$ touches the curve $$\log x$$ there and lies above it everywhere else.
2. **Apply it to $$x=q(a)/p(a)$$**, for each token with $$p(a)>0$$ (we assume $$q(a)>0$$ there; otherwise the KL is infinite).
3. **Average over $$p$$.** The sums below run over those tokens:

$$
\begin{aligned}
-\KL(p\,\|\,q)&=\sum_ap(a)\log\frac{q(a)}{p(a)}\\
&\le\sum_ap(a)\left(\frac{q(a)}{p(a)}-1\right)\\
&=\sum_aq(a)-\sum_ap(a)\\
&\le 1-1=0.
\end{aligned}
$$

So $$\KL(p\,\|\,q)\ge0$$, and it is $$0$$ only when $$q(a)=p(a)$$ for every token.

</div>

## Why minimizing cross-entropy loss minimizes KL

In this section, $$p$$ is the *data* distribution of the next token, $$p_{\text{data}}$$, and $$q$$ is the *model’s* distribution, $$\pit$$. Start from the identity:

$$
\mathrm{CE}(p,q)=H(p)+\KL(p\,\|\,q). \label{eq:ce-kl}
$$

Language models are trained by minimizing the average of $$-\log q(a)$$ over the next tokens $$a$$ in the data: the *negative log-likelihood*. For one position, the data distribution is a one-hot vector on the true token, and $$-\log q(a)$$ is exactly the cross-entropy between that vector and the model’s softmax. Averaged over the data, it is $$\mathrm{CE}(p_{\text{data}},\pit)$$. Since $$H(p_{\text{data}})$$ does not depend on $$\theta$$, [](#eq:ce-kl) says that minimizing the negative log-likelihood is the same as minimizing $$\KL(p_{\text{data}}\,\|\,\pit)$$: pulling the model toward the data distribution. Pretraining does this on documents; [supervised fine-tuning](sft) does it on chosen responses, and inherits both its strength and its ceiling from this fact.

The two directions of KL differ. That asymmetry matters throughout this site: supervised training minimizes $$\KL(p_{\text{data}}\,\|\,\pit)$$, while the penalty that keeps an RL-trained model close to its starting point is $$\KL(\pit\,\|\,\pi_{\text{ref}})$$, with the model first. [Forward versus reverse KL](forward-reverse-kl) explains why the order matters.

## KL between two models, token by token

For two models on the same prompt, the KL between their distributions over whole responses splits into a sum over tokens, because the log-probability of a response does ([the sequence probability](next-token#eq:seq-prob)).

By definition, a KL is an expectation under its first distribution:

$$
\KL(p\,\|\,q)=\sum_xp(x)\log\frac{p(x)}{q(x)}=\E_{x\sim p}\Big[\log\frac{p(x)}{q(x)}\Big].
$$

Here $$x$$ is a whole response $$\bm a=(a_0,a_1,\dots)$$, $$p$$ is $$\pit(\cdot\given s_0)$$ and $$q$$ is $$\pi_{\text{ref}}(\cdot\given s_0)$$:

$$
\begin{aligned}
\KL\big(\pit(\cdot\given s_0)\,\|\,\pi_{\text{ref}}(\cdot\given s_0)\big)
&=\sum_{\bm a}\pit(\bm a\given s_0)\log\frac{\pit(\bm a\given s_0)}{\pi_{\text{ref}}(\bm a\given s_0)}\\
&=\E_{\bm a\sim\pit}\Big[\log\frac{\pit(\bm a\given s_0)}{\pi_{\text{ref}}(\bm a\given s_0)}\Big]\\
&=\E_{\bm a\sim\pit}\Big[\sum_t\log\frac{\pit(a_t\given s_t)}{\pi_{\text{ref}}(a_t\given s_t)}\Big].
\end{aligned}
$$

Each term is computable from two forward passes, one through each model, over a sampled response. [Estimating the KL from samples](kl-estimators) turns this into the estimators used in practice.