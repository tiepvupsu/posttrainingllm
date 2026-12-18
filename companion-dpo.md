---
layout: "section"
lang: "en"
title: "DPO and its relatives"
slug: "companion-dpo"
permalink: "/companion-dpo"
---

Preference learning as a classification loss on the policy itself: no reward model, no sampling, no critic.

## DPO

**Idea.** Use the closed-form optimum of the KL objective to turn preference learning into a loss on preference pairs.

**Key equation.**

$$
\mathcal L_{\text{DPO}}=-\E\log\sigma\Big(\beta\log\frac{\pit(\bm a_w\given s_0)}{\pi_{\text{ref}}(\bm a_w\given s_0)}-\beta\log\frac{\pit(\bm a_l\given s_0)}{\pi_{\text{ref}}(\bm a_l\given s_0)}\Big) \label{eq:dpo}
$$

<div class="llmlink" markdown="1">

**In words**

[The KL optimum](companion-ideas#the-kl-penalty-and-where-it-leads) says the optimal policy satisfies $$r=\beta\log\frac{\pi^\star}{\pi_{\text{ref}}}+\beta\log Z$$. Read backwards: any policy *defines* a reward, $$\beta$$ times how much it has raised a response relative to the reference. Plug this implicit reward into [the Bradley–Terry loss](companion-rlhf#eq:rm-loss); $$\log Z$$ cancels in the difference. What remains: raise the winner's log-ratio relative to the loser's. The gradient is largest on pairs the model currently ranks wrongly.

</div>

**Pros**

-   No reward model, no sampling, no critic: the cost and stability of SFT.
-   With pairs from the current policy it reaches the same optimum as KL-regularized RL.

**Cons**

-   Offline DPO plateaus below online RL: it never sees its own new mistakes.
-   It constrains only the *margin*: both log-probabilities can fall, and the winner can become less likely while the loss improves (likelihood displacement). The mass then goes to responses outside the data.
-   When labels always agree, the margin is pushed to infinity: overfitting.
-   It lengthens responses, through biased data and the sum over tokens.

**Use it when** you have only preference pairs and a small budget. Iterative DPO, with fresh pairs scored by a reward model or a judge each round, gets close to online RL. On the running example one "A over B" pair takes accuracy from $$0.50$$ to $$0.68$$.

**Typical failures**

-   Watch the winner's and the loser's log-ratios separately, not just the loss.
-   Guards: an SFT term on the winner (RPO), early stopping, label smoothing, or IPO's finite target.
-   Pairs far from the policy's own outputs teach little.

In the book: [DPO: preferences without a reward model or RL](dpo).

## DPO's relatives

Write $$\ell(\bm a)=\log\pit(\bm a\given s_0)-\log\pi_{\text{ref}}(\bm a\given s_0)$$ and $$\Delta=\ell(\bm a_w)-\ell(\bm a_l)$$, so DPO's margin is $$\beta\Delta$$.

**IPO.** Fit the margin to a fixed target instead of pushing it to infinity. Fixes overfitting when a preference is always the same.

$$
\mathcal L_{\text{IPO}}=\E\Big[\big(\Delta-\tfrac1{2\tau}\big)^2\Big] \label{eq:ipo}
$$

**KTO.** Learns from single thumbs-up or thumbs-down labels, each compared with a reference point $$z_0$$. Fixes the need for pairs.

$$
\mathcal L_{\text{KTO}}=\E\big[\lambda_y(1-v(\bm a))\big],\qquad
v(\bm a)=\begin{cases}\sigma\big(\beta(\ell(\bm a)-z_0)\big)&\text{good response,}\\ \sigma\big(\beta(z_0-\ell(\bm a))\big)&\text{bad response.}\end{cases} \label{eq:kto}
$$

**SimPO.** Compares average log-probabilities per token, with no reference and a required margin $$\gamma$$. Saves memory and removes the push toward length, but loses the anchor to $$\pi_{\text{ref}}$$.

$$
\mathcal L_{\text{SimPO}}=-\E\log\sigma\Big(\frac{\beta}{\vert\bm a_w\vert}\log\pit(\bm a_w\given s_0)-\frac{\beta}{\vert\bm a_l\vert}\log\pit(\bm a_l\given s_0)-\gamma\Big) \label{eq:simpo}
$$

**ORPO.** The SFT loss on the winner plus $$\lambda$$ times a preference loss on the odds $$P/(1-P)$$ of winner and loser. One stage instead of SFT then DPO, and no reference model.

**Use them when** DPO overfits (IPO), labels are unpaired (KTO), memory is tight (SimPO, ORPO), or length grows (SimPO, or DPO with a length term).

In the book: [Variants](dpo#variants). A later chapter of the book, not yet on this site, treats them in depth.
