---
layout: "section"
lang: "en"
title: "PPO-RLHF and GRPO"
slug: "ppo-llm"
permalink: "/ppo-llm"
---

We now have every piece of PPO-RLHF: the [reward model](reward-model), the KL-shaped per-token reward and GAE ([token-level GAE](ac-llm)), and the [clipped update](ppo-clip). Here they are assembled, and GRPO is read off as a special case.

## One iteration of PPO-RLHF

The four models are the policy $$\pit$$, a frozen reference $$\pi_{\text{ref}}$$ (the SFT model), the critic $$V_\psi$$ and the reward model $$r_\phi$$ ([the cast](rlhf-cost#the-cast)).

1.  **Generate.** Sample a batch of prompts; generate one response per prompt with the current policy, which becomes $$\pi_{\theta_{\text{old}}}$$. Keep $$\log\pi_{\theta_{\text{old}}}(a_t\given s_t)$$ for every token.
2.  **Score.** Forward passes on the batch: $$\pi_{\text{ref}}$$ gives the per-token KL $$k_1(t)=\log\pit(a_t\given s_t)-\log\pi_{\text{ref}}(a_t\given s_t)$$, $$V_\psi$$ gives $$V_\psi(s_t)$$, and $$r_\phi$$ scores each full response.
3.  **Advantages.** Per-token rewards $$r_t$$ from the [token reward](ac-llm#eq:token-reward) (KL at every token, the score at the last); GAE with $$\gamma=1$$ gives $$\hat A_t$$ and targets $$y_t$$; whiten $$\hat A_t$$ over the batch.
4.  **Update, for a few epochs over minibatches:**
    -   policy loss: the [clipped surrogate](ppo-clip#eq:ppo-clip) with one ratio per token, $$\rho_t=\pit(a_t\given s_t)/\pi_{\theta_{\text{old}}}(a_t\given s_t)$$, averaged over the tokens of the minibatch;
    -   critic loss: $$(V_\psi(s_t)-y_t)^2$$, averaged over the same tokens;
    -   one optimizer step on the policy and one on the critic.

Each response is an episode and each token a sample. Two points are specific to language models.

**One ratio per token.** The clip acts on each token's $$\rho_t$$ separately. The sequence ratio $$\pit(\bm a\given s_0)/\pi_{\theta_{\text{old}}}(\bm a\given s_0)=\prod_t\rho_t$$ would be [exact](step-size#the-surrogate-objective), but a product of a thousand factors each within $$1\pm0.05$$ can be anywhere from $$e^{-50}$$ to $$e^{50}$$, and clipping it would discard almost every sample. Per-token ratios accept a small bias (each token is corrected as if earlier tokens had been sampled by the current policy) for a variance that does not grow with length; [the next chapter](is-revisited) works out both sides. How the per-token terms are averaged, over all tokens of the batch or per response first, matters for long responses ([Liu and others 2025](#ref-liu2025drgrpo)).

**The ratio is not $$1$$ at the start.** In principle $$\rho_t=1$$ for the first minibatch. In practice $$\log\pi_{\theta_{\text{old}}}$$ often comes from the fast inference engine that generated the batch, while $$\log\pit$$ comes from the training code, and the two [differ slightly](training-samples#the-generator-and-the-trainer-disagree-slightly). The ratio then starts away from $$1$$, and some tokens are clipped before training has moved anything. Systems either recompute $$\log\pi_{\theta_{\text{old}}}$$ with the training code or correct for the mismatch explicitly ([off-policy corrections](off-policy)).

## GRPO is PPO without the critic

[GRPO](grpo) ([Shao and others 2024](#ref-shao2024)) keeps the iteration above and changes three lines.

-   **Advantage.** For each prompt it samples a group of $$G$$ responses and gives every token of response $$i$$ the same advantage $$\hat A_i=(R_i-\bar R)/\hat\sigma$$: GAE with $$\lambda=1$$ and the critic replaced by the group mean ([why](ac-llm#why-the-critic-is-hard-to-train-on-language)). The critic, its loss and its memory are gone.
-   **KL.** The KL to $$\pi_{\text{ref}}$$ is not in the reward. It is a separate term in the loss, estimated per token with [$$k_3$$](kl-estimators#eq:k1k3).
-   **Reward.** With verifiable rewards there is no reward model either ([RLVR](rlvr)).

Written out, GRPO maximizes

$$
\E\Bigg[\frac1G\sum_{i=1}^G\frac1{\vert \bm a_i\vert }\sum_{t}\Big(\min\big(\rho_{i,t}\hat A_i,\
\mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)-\beta\,k_3(i,t)\Big)\Bigg], \label{eq:grpo-full}
$$

where $$\vert\bm a_i\vert$$ is the length of response $$i$$ and $$\rho_{i,t}$$ the ratio of its token $$t$$. This is [PPO's objective](ppo-clip#eq:ppo-clip) with a group advantage and a KL term. Everything in this chapter, including what the clip does not guarantee and the four diagnostics, applies to it unchanged.

On the discount prompt this is the computation of [where the clip stops each answer](grpo#reusing-a-batch-the-ratio-and-the-clip): in the group A, B, B, C, the A response can lift $$\pi(A)$$ only from $$0.5$$ to about $$0.6$$ per batch, however many epochs are run, while, as the [clip example](ppo-clip#the-clip-on-the-running-example) showed, the softmax can carry B and C past their own limits.

|                            | PPO-RLHF                                | GRPO                                  |
|:---------------------------|:----------------------------------------|:--------------------------------------|
| advantage                  | GAE over tokens, from $$V_\psi$$        | group-normalized, same for all tokens |
| critic                     | yes, trained alongside                  | none                                  |
| KL to $$\pi_{\text{ref}}$$ | in the per-token reward ($$k_1$$)       | in the loss ($$k_3$$)                 |
| step control               | per-token clip, $$1$$–$$4$$ epochs      | the same                              |
| networks in memory         | policy, critic, reference, reward model | policy, reference                     |

<div class="keyidea" markdown="1">

**Key idea**

PPO is two ideas that can be separated: a way to estimate advantages (a critic with GAE) and a way to take a safe step (the clipped ratio over a few epochs). GRPO keeps the second and replaces the first. RLOO with PPO-style clipping is another combination of the same two pieces.

</div>

**The vanilla method.** PPO-RLHF as above, or GRPO when the reward is verifiable and a critic is not worth its cost.

**Its limits.** Both assume the batch was generated by $$\pi_{\theta_{\text{old}}}$$ exactly. In real systems the generator runs ahead of the trainer, uses different numerics, or both, so the samples are more off-policy than the ratio knows. The next chapter deals with that.

## References

Liu, Zichen, and others. 2025. "Understanding R1-Zero-Like Training: A Critical Perspective." *arXiv Preprint arXiv:2503.20783*.
{: #ref-liu2025drgrpo .csl-entry}

Shao, Zhihong, and others. 2024. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." *arXiv Preprint arXiv:2402.03300*.
{: #ref-shao2024 .csl-entry}
