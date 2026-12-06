---
layout: "section"
lang: "en"
title: "Cross-entropy, entropy and KL"
slug: "entropy-kl"
permalink: "/entropy-kl"
---

We can compute the probability of any token sequence. Training needs a number that says how well those probabilities fit data, and RL needs a number that says how far one model has moved from another.

## Three quantities

For two distributions $$p$$ and $$q$$ over the same set (here, the vocabulary):

-   **Entropy** $$H(p)=-\sum_ap(a)\log p(a)$$ measures spread. It is $$0$$ when $$p$$ puts all its mass on one token and $$\log\vert \mathcal V\vert $$, its maximum, when $$p$$ is uniform. The entropy of $$\pit(\cdot\given s_t)$$ says how varied the model’s next token is at that point.

-   **Cross-entropy** $$\mathrm{CE}(p,q)=-\sum_ap(a)\log q(a)$$ is the average cost, in nats, of coding samples from $$p$$ with a code built for $$q$$. When $$p$$ is the data and $$q$$ the model, it is the expected negative log-probability the model assigns to the data.

-   **KL divergence** $$\KL(p\,\|\,q)=\sum_ap(a)\log\frac{p(a)}{q(a)}$$ measures how different $$q$$ is from $$p$$. It is never negative, and it is $$0$$ only when $$p=q$$.

Logarithms are natural, so all three are in nats; $$\log_2$$ would give bits.

## Why the training loss is a KL

The three are tied by one identity, obtained by adding and subtracting $$\sum_ap\log p$$:

$$
\mathrm{CE}(p,q)=H(p)+\KL(p\,\|\,q). \label{eq:ce-kl}
$$

Language models are trained by minimizing the average of $$-\log q(a)$$ over the next tokens $$a$$ in the data: the *negative log-likelihood*. For one position, the data distribution is a one-hot vector on the true token, and $$-\log q(a)$$ is exactly the cross-entropy between that vector and the model’s softmax. Averaged over the data, it is $$\mathrm{CE}(p_{\text{data}},\pit)$$. Since $$H(p_{\text{data}})$$ does not depend on $$\theta$$, [](#eq:ce-kl) says that minimizing the negative log-likelihood is the same as minimizing $$\KL(p_{\text{data}}\,\|\,\pit)$$: pulling the model toward the data distribution. Pretraining does this on documents; supervised fine-tuning does it on chosen responses ([Supervised fine-tuning (SFT)](sft#sec:sft)), and inherits both its strength and its ceiling from this fact.

<div class="workedexample" markdown="1">

**Worked example: entropy, cross-entropy and KL for one token**

At some position the data’s next token is A, B or C with frequencies $$p=(0.7,0.2,0.1)$$, and the model predicts $$q=(0.5,0.25,0.25)$$. Check [](#eq:ce-kl), and compare the KL in both directions.

</div>

*In code:*

```
H = lambda p: -(p * np.log(p)).sum()              # entropy
CE = lambda p, q: -(p * np.log(q)).sum()          # cross-ent.
KL = lambda p, q: (p * np.log(p / q)).sum()
p = np.array([0.7, 0.2, 0.1])      # data: next-token freq.
q = np.array([0.5, 0.25, 0.25])    # the model
print(f"H(p) = {H(p):.3f}, H(q) = {H(q):.3f}")
print(f"CE(p,q) = {CE(p, q):.3f} = H(p) + KL(p||q)"
      f" = {H(p):.3f} + {KL(p, q):.3f}")
print(f"KL(q||p) = {KL(q, p):.3f}  (not symmetric)")
```

*Output:*

```
H(p) = 0.802, H(q) = 1.040
CE(p,q) = 0.901 = H(p) + KL(p||q) = 0.802 + 0.099
KL(q||p) = 0.117  (not symmetric)
```

The model is more spread out than the data ($$H(q)>H(p)$$), and the loss exceeds the data’s own entropy by the KL. The two directions of KL differ. That asymmetry matters throughout this site: supervised training minimizes $$\KL(p_{\text{data}}\,\|\,\pit)$$, while the penalty that keeps an RL-trained model close to its starting point is $$\KL(\pit\,\|\,\pi_{\text{ref}})$$, with the model first.

## KL between two models, token by token

For two models on the same prompt, the KL between their distributions over whole responses splits over tokens, because log-probabilities do [equation (2) in the next-token model](next-token#eq:seq-prob):

$$
\KL\big(\pit(\cdot\given s_0)\,\|\,\pi_{\text{ref}}(\cdot\given s_0)\big)
=\E_{\bm a\sim\pit}\Big[\sum_t\log\frac{\pit(a_t\given s_t)}{\pi_{\text{ref}}(a_t\given s_t)}\Big].
$$

Each term is computable from two forward passes, one through each model, over a sampled response. *From the closed form to practice: estimating the KL from samples* turns this into the estimators used in practice.

<div class="keyidea" markdown="1">

**Key idea**

Entropy measures spread, cross-entropy measures the cost of using the model on data, and KL measures the difference between two distributions; $$\mathrm{CE}=H+\KL$$. Minimizing the next-token loss therefore minimizes the KL from the data to the model. The KL between two language models is an expected sum of per-token log-ratios.

</div>
