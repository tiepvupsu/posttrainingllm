---
layout: "section"
lang: "en"
title: "Token-level GAE in PPO-RLHF"
slug: "ac-llm"
permalink: "/ac-llm"
---

We have the actor–critic loop and [GAE](gae). Here they meet the tokens of a response, where they make up the advantage side of PPO-RLHF.

## Rewards, values and advantages per token

In PPO-RLHF ([Ziegler and others 2019](#ref-ziegler2019); [Ouyang and others 2022](#ref-ouyang2022)) the actor is the policy LLM and the critic $$V_\psi$$ is a second copy with a scalar head ([the cast](rlhf-cost#the-cast)). A response $$\bm a=(a_0,\dots,a_{T-1})$$ to a prompt $$s_0$$ is an episode of $$T$$ steps, and the reward is split over tokens: the KL penalty at every token, the reward model's score $$r_\phi$$ at the last one,

$$
r_t=-\beta\,k_1(t)+\1[t=T-1]\,r_\phi(s_0,\bm a),\qquad k_1(t)=\log\frac{\pit(a_t\given s_t)}{\pi_{\text{ref}}(a_t\given s_t)}. \label{eq:token-reward}
$$

Summed over $$t$$, this is the [shaped reward](basic-loop#eq:shaped-reward) of the basic loop; spreading it over tokens lets each token pay for its own KL. Then everything in this chapter applies unchanged, with $$\gamma=1$$ (a response is short enough that no discount is needed) and typically $$\lambda=0.95$$:

1.  **Generate** the response, recording $$\pit$$, $$\pi_{\text{ref}}$$ and $$V_\psi$$ at every position: three forward passes.
2.  **Score** the full response with $$r_\phi$$, and form $$r_t$$ from [](#eq:token-reward).
3.  **TD errors** $$\delta_t=r_t+V_\psi(s_{t+1})-V_\psi(s_t)$$, with $$V_\psi(s_T)=0$$ after the end-of-sequence token.
4.  **GAE** backwards over the tokens, $$\hat A_t=\delta_t+\lambda\hat A_{t+1}$$, and critic targets $$y_t=\hat A_t+V_\psi(s_t)$$.

The policy update that consumes $$\hat A_t$$ is PPO's clipped objective (next chapter).

**Initializing the critic.** A random scalar head would make every early advantage noise. InstructGPT initialized the critic from the reward model ([Ouyang and others 2022](#ref-ouyang2022)), which already maps text to a score. That helps, but the reward model was trained on *finished* responses, and the critic must score *prefixes*, so it starts biased. A common remedy is to train the critic alone for some steps on rollouts of the initial policy before the actor moves.

## How far the reward reaches

<div class="example" markdown="1">

**Example: one reward, a thousand tokens**

Ignore the KL terms, so the only reward is $$R$$ at the last token. With $$\gamma=1$$, [GAE](gae#eq:gae) gives the advantage at token $$t$$ as $$\sum_k\lambda^k\delta_{t+k}$$, and $$R$$ enters only through the last TD error, $$\delta_{T-1}=R-V_\psi(s_{T-1})$$, with weight $$\lambda^{T-1-t}$$. With $$\lambda=0.95$$:

| tokens before the end, $$T-1-t$$                  |  $$10$$  |  $$100$$  |       $$500$$       |      $$1000$$       |
|:--------------------------------------------------|:--------:|:---------:|:-------------------:|:-------------------:|
| weight of $$R$$ in $$\hat A_t$$, $$0.95^{T-1-t}$$ | $$0.60$$ | $$0.006$$ | $$7\times10^{-12}$$ | $$5\times10^{-23}$$ |

A token a hundred positions before the end hardly sees the reward. Its advantage is almost entirely $$\sum_k\lambda^k\big(V_\psi(s_{t+k+1})-V_\psi(s_{t+k})\big)$$: how the *critic's* prediction moved over the next few dozen tokens.

</div>

So for long responses, $$\lambda<1$$ does not trade a little bias for a little variance; it hands nearly all the credit to the critic. If the critic is good, this is the [per-token credit](values#credit-per-token) we wanted. If it is not, early tokens are trained on the critic's errors. With chain-of-thought responses of thousands of tokens this matters: an analysis of PPO on long reasoning traces reports that it collapses unless the critic is pre-trained and the critic's targets use $$\lambda=1$$ ([Yuan and others 2025](#ref-yuan2025vcppo)).

## Why the critic is hard to train on language

On CartPole the critic sees the same kinds of states thousands of times and learns their value. On the [language model](gae-experiment#on-a-language-model) its explained variance stayed near $$0$$ for the whole run. On language:

-   **Every state is new.** A prefix of a response is almost never seen twice, so the critic must generalize from one terminal number per response to thousands of prefixes.
-   **The target moves.** $$V^\pi$$ is the policy's chance of finishing well from here, and the policy changes every step. The critic is always estimating a value for a policy that no longer exists.
-   **It is a whole model.** The critic is as large as the policy and is trained with Adam, which roughly doubles training memory ([the memory bill](rlhf-cost#the-memory-bill)).

<div class="keyidea" markdown="1">

**Key idea**

GRPO is what remains of GAE when the critic is removed. With $$\lambda=1$$ and $$\gamma=1$$, GAE gives $$\hat A_t=R-V_\psi(s_t)$$. Replace the critic by a number that depends only on the prompt, the group mean $$\bar R$$, and every token of response $$i$$ gets $$R_i-\bar R$$: the [GRPO](grpo) advantage before dividing by $$\hat\sigma$$. It gives up per-token credit in exchange for not training, storing or trusting a critic.

</div>

Which trade is better depends on the task. Where credit really is local, a critic can pay for itself. For verifiable-reward reasoning, where the reward is one bit at the end of a long trace, the critic-free methods of [RLVR](rlvr) have become the default.

**The vanilla method.** PPO-RLHF's advantage: per-token rewards (KL at every token, the score at the last), a critic initialized from the reward model, GAE with $$\gamma=1$$ and $$\lambda=0.95$$.

**Its limits.** The critic is expensive and, on long responses, often wrong; $$\lambda<1$$ then hands the early tokens its errors. And the advantages are still used for one gradient step per batch. The next chapter reuses each batch for several steps without letting the policy move too far.

## References

Ouyang, Long, and others. 2022. "Training Language Models to Follow Instructions with Human Feedback." In *Advances in Neural Information Processing Systems*.
{: #ref-ouyang2022 .csl-entry}

Yuan, Yufeng, Yu Yue, Ruofei Zhu, Tiantian Fan, and Lin Yan. 2025. "What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret." *arXiv Preprint arXiv:2503.01491*.
{: #ref-yuan2025vcppo .csl-entry}

Ziegler, Daniel M., and others. 2019. "Fine-Tuning Language Models from Human Preferences." *arXiv Preprint arXiv:1909.08593*.
{: #ref-ziegler2019 .csl-entry}
