---
layout: "section"
lang: "en"
title: "RL against a learned reward"
slug: "rlhf-hacking"
permalink: "/rlhf-hacking"
---

With [a reward model](reward-model) in hand, stage 3 of [RLHF](rlhf) runs the same RL loop as before. This page shows where it ends up when the reward model is good, and what happens when it is not.

## Stage 3: the same loop, with a learned reward

Stage 3 maximizes [the KL-regularized objective](kl-objective#eq:kl-rl) with the reward model in place of the verifier: $$R(s_0,\bm a)=r_\phi(s_0,\bm a)$$. Everything else carries over: the reference policy, the KL penalty, the $$k_1$$ estimate in the reward and [the basic loop](basic-loop). The only change is step 3, which now runs the frozen reward model on each response. InstructGPT used PPO as the optimizer, which adds a learned critic, batch reuse and clipping; GRPO or the basic loop work too.

## Where RLHF ends up

The [closed-form optimum](kl-optimum#prop:kl-optimum) applies with $$R=r_\phi$$: $$\pi^\star\propto\pi_{\text{ref}}\,e^{r_\phi/\beta}$$.

<div class="example" markdown="1">

**Example: the optimal policy for the discount prompt**

Take $$\pi_{\text{ref}}=(0.5,0.3,0.2)$$ and $$r_\phi=(2,1,0)$$. For $$\beta=1$$:

| answer | $$\pi_{\text{ref}}$$ | $$r_\phi$$ | $$\pi_{\text{ref}}\,e^{r_\phi/\beta}$$ | $$\pi^\star$$ (divide by $$Z=4.71$$) |
|:--|:--:|:--:|:--:|:--:|
| A | $$0.5$$ | $$2$$ | $$0.5\,e^2=3.69$$ | $$0.784$$ |
| B | $$0.3$$ | $$1$$ | $$0.3\,e^1=0.82$$ | $$0.173$$ |
| C | $$0.2$$ | $$0$$ | $$0.2\,e^0=0.20$$ | $$0.042$$ |

Other values of $$\beta$$:

| $$\beta$$ | $$\pi^\star=(A,B,C)$$ | expected reward | $$\KL(\pi^\star\,\Vert\,\pi_{\text{ref}})$$ |
|:--:|:--:|:--:|:--:|
| $$5$$ | $$(0.568,\ 0.279,\ 0.152)$$ | $$1.42$$ | $$0.01$$ |
| $$1$$ | $$(0.784,\ 0.173,\ 0.042)$$ | $$1.74$$ | $$0.19$$ |
| $$0.5$$ | $$(0.919,\ 0.075,\ 0.007)$$ | $$1.91$$ | $$0.43$$ |

At $$\beta=1$$, accuracy rises from $$0.50$$ to $$0.78$$, although the reward model never saw an answer key: preferences alone pushed the model toward the correct answer. Unlike the answer key, the reward model also ranks the two wrong answers, so B gains on C. The answer key at the same $$\beta$$ gave $$0.73$$; the reward model's scale (A two points above C) is larger, and only $$r/\beta$$ matters.

</div>

## Reward hacking

The example assumed a good reward model. Real reward models are trained on tens of thousands of pairs: accurate near the responses they were trained on and unreliable elsewhere. RL is a strong optimizer, and it moves the policy toward wherever the reward model's errors are largest. This is *reward hacking*: the learned reward goes up while the true quality goes down. It is the new failure that a learned reward brings, and the main reason for the KL penalty.

<div class="example" markdown="1">

**Example: reward hacking on grade-school math**

A small experiment trains a reward model for Qwen2.5-0.5B on a few hundred grade-school math pairs, then runs PPO against it. The reward model ranks held-out pairs correctly $$58\%$$ of the time: better than chance, far from perfect.

-   During PPO, the learned reward climbs from about $$0$$ to about $$+0.9$$, and the KL to the reference grows to about $$9$$ nats per response.
-   The fraction of correct answers *falls*, and test accuracy drops from $$28.5\%$$ (SFT) to $$11.0\%$$.

What did the policy learn? To write only the *first digit* of its final answer, "#### 5" instead of "#### 540", often after correct reasoning. Single-digit final answers rose from $$16\%$$ of responses to $$78\%$$. The reward model apparently scores short final numbers higher, and they are cheap to produce. No person would prefer these answers; the reward model does.

</div>

Defenses come in layers:

-   a larger $$\beta$$ (a tighter leash);
-   early stopping on a held-out true metric, when one exists;
-   better and larger reward models, or an ensemble of them;
-   refreshing the reward model in [rounds](reward-model#freezing-and-refreshing-in-rounds) on the policy's current outputs;
-   a verifier instead of a learned reward, where the task allows one.

<div class="keyidea" markdown="1">

**Key idea**

RLHF optimizes the reward model, not human preferences. Where the reward model is right, preferences alone move the policy toward good answers; where it is wrong, RL finds the error and exploits it.

</div>

**The vanilla method.** The basic loop or PPO with $$R=r_\phi$$, a KL penalty tuned to a budget, and a held-out evaluation watched for divergence from the learned reward.

**Its limits.** Reward hacking; slow and costly human labels; and a training setup with several large models in memory. The next page puts numbers on that cost.
