---
layout: "section"
lang: "en"
title: "The cost of RLHF: how many models"
slug: "rlhf-cost"
permalink: "/rlhf-cost"
---

[RLHF](rlhf-hacking) works, but it is expensive. This page lists every model the training run holds, puts a memory figure on them, and shows that much of what came after RLHF can be read as removing models from the list.

## The cast

The basic loop needs three copies of the SFT model: the policy, the reference and the reward model. PPO-based RLHF adds two more roles. Keeping them straight removes most of the confusion in RL papers.

| symbol | role |
|:--|:--|
| $$\pit$$ | the *policy* being trained; started from the SFT model, updated every step |
| $$\pi_{\text{ref}}$$ | the *reference*: a frozen copy of the SFT model, used only in the KL penalty |
| $$\pi_{\theta_{\text{old}}}$$ | the policy that *generated the current batch*, used in the [importance ratio](grpo#reusing-a-batch-the-ratio-and-the-clip); refreshed every batch |
| $$r_\phi$$ | the *reward model*: trained on comparisons, then frozen |
| $$V_\psi$$ | the *critic*: another copy with a one-number head, trained during RL to predict the reward from a partial response ([what a critic is](rlvr-limits#what-a-critic-is)); PPO only |

The reference and the old policy are the pair most often confused. The reference anchors the policy to where RL *started*, over the whole run; the old policy anchors each update to where the policy was *a moment ago*, so a batch stays valid for a few steps. (The old policy is a snapshot of $$\pit$$, so it costs no extra memory.)

## The memory bill

A frozen model needs only its weights: $$2$$ bytes per parameter in 16-bit precision. A model trained with the Adam optimizer in mixed precision needs about $$16$$ bytes per parameter: $$2$$ for the 16-bit weights, $$2$$ for the gradients, $$4$$ for a 32-bit master copy of the weights, and $$8$$ for Adam's two running averages.

| model | output | trained during RL? | memory per parameter |
|:--|:--|:--|:--|
| policy $$\pit$$ | vocabulary | yes | $$\approx16$$ bytes |
| reference $$\pi_{\text{ref}}$$ | vocabulary | frozen | $$2$$ bytes |
| reward model $$r_\phi$$ | one number | frozen | $$2$$ bytes |
| critic $$V_\psi$$ | one number | yes | $$\approx16$$ bytes |

<div class="example" markdown="1">

**Example: the bill for a 7B model**

With $$7\times10^9$$ parameters, each trained model costs $$7\times10^9\times16$$ bytes $$\approx112$$ GB and each frozen one $$\approx14$$ GB. Policy and critic together: $$224$$ GB; reference and reward model: $$28$$ GB; about $$250$$ GB before counting activations and the memory needed to generate responses. That is more than three 80 GB GPUs just to hold the state, which is why RLHF runs are spread across many GPUs.

</div>

## What later methods remove

-   **GRPO and RLOO drop the critic.** The baseline is the average reward of several samples for the same prompt ([GRPO](grpo)). Removing a trained model is the biggest single cut.
-   **RLVR drops the reward model.** The reward is a program ([verifiable rewards](rlvr)).
-   **DPO drops the reward model, the critic and the sampling** ([DPO](dpo)): only the policy and a frozen reference remain.
-   **LoRA shares one backbone.** Freeze the base weights and train small adapters for the policy. The reference is then the base with the adapter switched off, at no extra cost, and the $$16$$-byte cost applies only to the adapter's parameters.
-   **Precompute the frozen parts.** Score each batch with the reference and the reward model once, cache the results, and unload those models before the training steps.

In this light, the progression from PPO-based RLHF (four models, two trained) to GRPO with verifiable rewards (two models, one trained) to DPO (two models, one trained, no generation) is largely a story about memory.

<div class="keyidea" markdown="1">

**Key idea**

PPO-based RLHF holds a trained policy and critic and a frozen reference and reward model, with generation inside the loop. Each later method removes one or more of these.

</div>

**Its limits.** Even without a critic, RLHF needs a reward model and online generation. [The closed-form optimum](kl-optimum#eq:pistar) suggests a shortcut: if we know what the optimal policy looks like, perhaps we can fit it to the comparisons directly, with no reward model and no RL loop. That is the next page.
