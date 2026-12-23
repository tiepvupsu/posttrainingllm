---
layout: "section"
lang: "en"
title: "Truncated importance weights"
slug: "truncated-is"
permalink: "/truncated-is"
---

[Per-token ratios](is-revisited#per-token-ratios) do not compound, but a single ratio can still be large: a token that the sampler almost never writes and the trainer likes gets a big weight. This page caps the ratios. Throughout, $$\pi_b$$ is the behavior policy that produced the samples and $$\pi$$ the policy being trained.

## Truncation: bias for variance

The simplest fix is to cap each ratio at a constant $$c$$:

$$
\bar\rho_t=\min(\rho_t,\,c),\qquad \rho_t=\frac{\pi(a_t\given s_t)}{\pi_b(a_t\given s_t)}. \label{eq:truncated-is}
$$

This is *truncated importance sampling*. The weights can no longer exceed $$c$$, so the variance is bounded. The price is a bias: whenever $$\rho_t>c$$, the sample counts for less than it should, so the estimate leans toward $$\pi_b$$. The bias is small when large ratios are rare, which is the case when $$\pi_b$$ is close to $$\pi$$.

<div class="example" markdown="1">

**Example: the same cap on products and on single tokens**

Take the $$20{,}000$$ simulated responses of [the previous page](is-revisited#the-weight-of-a-whole-response), $$1{,}000$$ tokens each, with per-token probabilities $$\pi_b=(0.60,0.40)$$ and $$\pi=(0.62,0.38)$$.

-   **Cap the response weight at $$c=2$$.** The standard deviation falls from $$2.1$$ to $$0.65$$. But the mean, which should be $$1$$, falls to $$0.69$$: a large bias, because at this length the part of the weights above $$2$$ is almost a third of their mean.
-   **Cap each token's ratio at $$c=2$$.** The per-token ratios are $$0.62/0.60=1.03$$ and $$0.38/0.40=0.95$$, far below $$2$$. The cap changes nothing.

</div>

The general rule: truncation is cheap for per-token ratios, which are usually close to $$1$$, and expensive for products, which are not.

**Truncation and PPO's clip are different.**

-   **PPO's clip**, $$\min(\rho\hat A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\hat A)$$ ([PPO](ppo-clip#eq:ppo-clip)), stops the *gradient* once the policy has moved far enough in the direction the advantage asks. It limits the step.
-   **Truncation** multiplies the whole term by $$\min(\rho,c)$$, a constant with respect to $$\theta$$. It limits how much one sample can count.

The two are used together.

## V-trace and Retrace

Truncated ratios also appear inside value targets. A [critic](critic-targets) is trained on targets built from the TD errors $$\delta_k=r_k+\gamma V(s_{k+1})-V(s_k)$$ along a trajectory. If the trajectory came from $$\pi_b$$, those targets describe $$\pi_b$$'s values, not $$\pi$$'s. V-trace ([Espeholt and others 2018](#ref-espeholt2018)) reweights each TD error by truncated ratios:

$$
v_t=V(s_t)+\sum_{k\ge t}\gamma^{k-t}\Big(\prod_{j=t}^{k-1}c_j\Big)\,\bar\rho_k\,\delta_k,
\qquad \bar\rho_k=\min(\bar\rho,\rho_k),\quad c_j=\min(\bar c,\rho_j). \label{eq:vtrace}
$$

Read it in three steps.

1.  **On-policy, it is the Monte Carlo target.** With $$\pi_b=\pi$$ every ratio is $$1$$, and $$v_t=V(s_t)+\sum_k\gamma^{k-t}\delta_k$$: the Monte Carlo return, written as a sum of TD errors (the $$V$$ terms telescope, as in [GAE](gae#eq:gae) with $$\lambda=1$$).
2.  **Each TD error gets its own capped ratio** $$\bar\rho_k$$, so the target corrects for actions that $$\pi$$ would take more or less often than $$\pi_b$$.
3.  **The traces** $$c_j$$ shrink the influence of TD errors further in the future. When $$\pi$$ would rarely have taken an action that $$\pi_b$$ took, everything after it says little about $$\pi$$, and the trace cuts it off.

The cap $$\bar\rho$$ decides which policy's values the target describes: with $$\bar\rho=\infty$$ it is $$\pi$$'s; with a small $$\bar\rho$$, a policy between $$\pi_b$$ and $$\pi$$. IMPALA uses $$\bar\rho=\bar c=1$$. Retrace ([Munos and others 2016](#ref-munos2016)) is the same idea for action values, with traces $$c_j=\lambda\min(1,\rho_j)$$. Both come from per-decision importance sampling ([Precup, Sutton, and Singh 2000](#ref-precup2000)), made safe by the cap.

For language models these value-target corrections matter only when a critic is trained (PPO), and the usual setting, a few updates of lag, keeps the ratios near $$1$$. The idea that carries over is the cap on per-token ratios.

## When the inference and training engines disagree {#engine-mismatch}

[Sampling responses for training](training-samples#the-generator-and-the-trainer-disagree-slightly) noted this problem in Part I; here is the fix. A typical RL system for language models samples with a fast inference engine and computes gradients with a training framework. Both load the same weights, so the samples look on-policy. They are not quite. The two programs use different kernels, different orders of floating-point additions, often different precision (bf16 or fp8 sampling, fp32 accumulation in training), and for mixture-of-experts models sometimes a different choice of expert. So the probability the sampler used, $$\pi_b(a_t\given s_t)$$, differs from the probability the trainer computes for the same token and the same weights, $$\pi_{\theta_{\text{old}}}(a_t\given s_t)$$. For most tokens the difference is tiny. For a few it is not, and those few are where training can go wrong ([Yao and others 2025](#ref-yao2025mismatch)).

<div class="example" markdown="1">

**Example: three tokens, two engines**

| token                             | sampler $$\pi_b$$ | trainer $$\pi_{\theta_{\text{old}}}$$ |   ratio   | capped at $$c=2$$ |
|:----------------------------------|:-----------------:|:-------------------------------------:|:---------:|:-----------------:|
| "$25" after "divide"              |     $$0.80$$      |               $$0.76$$                | $$0.95$$  |     $$0.95$$      |
| a rare word                       |     $$0.010$$     |               $$0.030$$               |  $$3.0$$  |      $$2.0$$      |
| a token the sampler over-produces |     $$0.030$$     |               $$0.001$$               | $$0.033$$ |     $$0.033$$     |

Without a correction, each sampled token gets weight $$1$$ in the update.

-   **The third token is the dangerous one.** The sampler writes it $$30$$ times as often as the trainer believes, so the trainer sees it $$30$$ times more often than its own policy would produce it, and pushes on it accordingly. If its advantage is negative, the trainer keeps pushing down a token it already gives probability $$0.001$$, and such pushes on near-zero probabilities make the largest gradients. The ratio $$0.033$$ shrinks that sample's weight to what the trainer's own policy would give it.
-   **The second token** is under-sampled; its ratio $$3$$ is capped at $$2$$ to keep one rare sample from dominating.

</div>

The fix is a truncated importance weight on every token, computed from the two engines' log-probabilities, in front of the usual PPO term:

$$
\mathcal L(\theta)=-\frac1{\vert \mathcal D\vert }\sum_{\bm a\in\mathcal D}\sum_t
\underbrace{\min\Big(\frac{\pi_{\theta_{\text{old}}}(a_t\given s_t)}{\pi_b(a_t\given s_t)},\,c\Big)}_{\text{engine correction, a constant}}
\cdot\underbrace{\min\big(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\big)}_{\text{PPO term, }r_t=\pit/\pi_{\theta_{\text{old}}}}. \label{eq:tis}
$$

The sampler returns $$\log\pi_b(a_t\given s_t)$$ for each token at no extra cost, and the trainer computes $$\log\pi_{\theta_{\text{old}}}$$ anyway for PPO's ratio, so the correction is nearly free. Values of $$c$$ around $$2$$ are common.

<div class="pitfall" markdown="1">

**Pitfall: assuming the sampler is on-policy**

A run that slowly collapses with no change in code or data can be this mismatch. Log, for each batch, the mean and the maximum over tokens of $$\vert\log\pi_{\theta_{\text{old}}}(a_t\given s_t)-\log\pi_b(a_t\given s_t)\vert$$. The mean is usually small; a maximum that grows over training, or jumps after an engine upgrade or a switch to lower-precision sampling, is the warning.

</div>

**Top-$$p$$ and the support condition.** [The importance identity](is-revisited#eq:is-identity) needs $$\pi_b(a)>0$$ wherever $$\pi(a)>0$$. Sampling with top-$$p$$ or top-$$k$$ ([decoding settings](sampling#decoding-settings-change-the-distribution)) sets $$\pi_b(a)=0$$ for every token outside the kept set, while the trainer's softmax gives them small positive probability. Those tokens are never sampled, so no weight can account for them: the gradient is an estimate for the truncated policy, not for $$\pi$$. The usual practice is to sample at temperature $$1$$ with no top-$$p$$ or top-$$k$$ during training, and to keep those settings for evaluation and serving.

<div class="keyidea" markdown="1">

**Key idea**

Cap each per-token importance weight, $$\min(\rho_t,c)$$: a little bias for bounded variance. The same cap, with the sampler's and the trainer's log-probabilities, corrects the mismatch between inference and training engines at almost no cost.

</div>

**The vanilla method.** Per-token truncated weights with $$c\approx2$$ in front of the PPO term, sampling at temperature $$1$$ without top-$$p$$.

**Its limits.** Truncation works only when the sampler is close to the trainer. The next page makes the sampler deliberately several updates old, for speed.

## References

Espeholt, Lasse, Hubert Soyer, Rémi Munos, Karen Simonyan, Volodymyr Mnih, Tom Ward, Yotam Doron, et al. 2018. "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures." In *Proceedings of the 35th International Conference on Machine Learning (ICML)*.
{: #ref-espeholt2018 .csl-entry}

Munos, Rémi, Tom Stepleton, Anna Harutyunyan, and Marc G. Bellemare. 2016. "Safe and Efficient Off-Policy Reinforcement Learning." In *Advances in Neural Information Processing Systems (NeurIPS)*.
{: #ref-munos2016 .csl-entry}

Precup, Doina, Richard S. Sutton, and Satinder Singh. 2000. "Eligibility Traces for Off-Policy Policy Evaluation." In *Proceedings of the 17th International Conference on Machine Learning (ICML)*.
{: #ref-precup2000 .csl-entry}

Yao, Feng, and others. 2025. "On the Rollout-Training Mismatch in Modern RL Systems."
{: #ref-yao2025mismatch .csl-entry}
