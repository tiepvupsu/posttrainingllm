---
layout: "section"
lang: "en"
title: "PPO with a critic"
slug: "companion-ppo"
permalink: "/companion-ppo"
---

Actor–critic with generalized advantage estimation, and PPO's clipped update on top: the algorithm of classic RLHF.

## The method

**Idea.** Train a second network to predict the final reward from a partial response, and use the changes in its prediction as per-token credit.

**Key equation.**

$$
\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t),\qquad
\hat A_t=\sum_{k\ge0}(\gamma\lambda)^k\,\delta_{t+k} \label{eq:gae}
$$

then [the clipped objective](companion-ideas#reusing-a-batch-the-importance-ratio-and-the-clip) with $$\hat A_t$$.

<div class="llmlink" markdown="1">

**In words**

$$V_\psi(s_t)$$ guesses the final score after seeing the first $$t$$ tokens. The TD error $$\delta_t$$ is how much token $$a_t$$ changed that guess: a token that makes the answer look more likely to be right gets positive credit. GAE averages these one-step judgments with weights that decay by $$\lambda$$ per step. $$\lambda=0$$ trusts the critic completely; $$\lambda=1$$ uses it only as a baseline and gives $$\hat R_t-V_\psi(s_t)$$. In LLM RLHF the reward $$r_t$$ is the per-token $$-\beta k_1$$, plus the reward model's score on the last token, with $$\gamma=1$$.

</div>

## Pros and cons

**Pros**

-   Per-token credit, in principle: it can tell which part of the response helped.
-   Reuses each batch for several epochs.
-   Mature: well-tuned PPO matches or beats DPO in controlled RLHF comparisons.

**Cons**

-   Four models in memory: the policy and the critic (trained), the reference and the reward model (frozen).
-   A critic on language is hard to train. In the book's 0.5B experiment its explained variance stayed near $$0$$, and $$\lambda=1$$, which ignores it except as a baseline, won.
-   Many settings to tune: $$\epsilon$$, epochs, $$\lambda$$, $$\beta$$, the critic's learning rate, warm-up.

**Use it when** rewards come from a learned model, the budget allows the engineering, and per-token credit matters.

## Typical failures

-   Several epochs without the clip: in the book's experiment the KL passed $$4$$ and accuracy fell to $$0$$ within ten steps.
-   A critic used before it is warmed up; dropout left on; scoring tokens that differ from the sampled ones.
-   With $$\lambda=0.95$$ the final reward barely reaches tokens a hundred positions back, so their credit comes from an inaccurate critic.

In the book: [Training the critic](critic-targets), [Generalized advantage estimation](gae), [The λ dial in practice](gae-experiment), [Token-level GAE in PPO-RLHF](ac-llm), [PPO: the clipped ratio](ppo-clip), [What the clip buys](ppo-experiment), [PPO-RLHF and GRPO](ppo-llm).
