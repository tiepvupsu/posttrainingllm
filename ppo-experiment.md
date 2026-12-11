---
layout: "section"
lang: "en"
title: "What the clip buys"
slug: "ppo-experiment"
permalink: "/ppo-experiment"
---

We have [PPO](ppo-clip) and its [diagnostics](ppo-details). Here we remove the clip, or the extra passes, and see what each contributes: first on a 0.5B language model, then on CartPole.

## On a language model

**Setup.** As in the [REINFORCE experiment](reinforce#experiment-reinforce-on-a-language-model): Qwen2.5-0.5B after SFT, percent problems, reward $$1$$ or $$0$$ at the end, $$16$$ prompts $$\times$$ $$8$$ responses per step, $$40$$ steps.

-   **Advantage:** [GRPO's](grpo). Each response's reward minus its group's mean, divided by the group's standard deviation, given to every token of the response.
-   **Policy loss:** the [clipped surrogate](ppo-clip#eq:ppo-clip) with one ratio per token. Each batch of $$128$$ responses is split into $$4$$ minibatches. No critic and no KL term.
-   **Three runs**, one seed each:
    -   **clip, 4 epochs:** $$\epsilon=0.2$$, four passes over the batch, so $$16$$ optimizer steps per batch;
    -   **no clip, 4 epochs:** the plain surrogate $$\rho_t\hat A_t$$, also $$16$$ steps;
    -   **clip, 1 epoch:** one pass, $$4$$ steps. The ratio stays close to $$1$$, so the clip rarely acts.

The diagnostics are averaged over the tokens and the minibatch steps of each batch.

<figure id="fig:llm-ppo" markdown="1">

![Figure]({{ '/assets/figures/llm-ppo.png' | relative_url }})

<figcaption markdown="span">GRPO-style updates on Qwen2.5-0.5B with the percent problems, one seed each. Left: greedy accuracy on $$200$$ held-out problems. Middle: approx-KL between the policy that sampled each batch and the policy during the updates (log scale). Right: average entropy of the next-token distribution on the sampled responses.</figcaption>
</figure>

| test accuracy after step |  $$0$$   |  $$10$$  |  $$20$$  |  $$30$$  |  $$40$$  | approx-KL per batch |
|:-------------------------|:--------:|:--------:|:--------:|:--------:|:--------:|:-------------------:|
| clip, 4 epochs           | $$0.68$$ | $$0.87$$ | $$0.89$$ | $$0.91$$ | $$0.87$$ |  $$0.02$$–$$0.04$$  |
| no clip, 4 epochs        | $$0.68$$ | $$0.01$$ | $$0.00$$ | $$0.00$$ | $$0.00$$ |    up to $$5.7$$    |
| clip, 1 epoch            | $$0.68$$ | $$0.91$$ | $$0.97$$ | $$0.96$$ | $$0.95$$ |   below $$0.006$$   |

**What the curves show.**

-   **Without the clip, the run is destroyed in ten steps.** The KL is $$0.26$$ on the very first batch, six times the clipped run's, and reaches $$4.5$$ and $$5.7$$ at steps $$5$$ and $$6$$. The entropy jumps from $$0.35$$ to above $$4$$ nats per token, like choosing among dozens of tokens at every position, and responses grow from $$63$$ tokens to about $$110$$, near the $$128$$-token cap. By step $$10$$ no response is right. It never recovers: when every response in a group is wrong, every GRPO advantage in the group is $$0$$, so there is no gradient left to undo the damage. This is the [step too far](step-size#a-step-too-far) in its starkest form.
-   **With the clip, four epochs are safe but not better.** The run never collapses, but it is behind the one-epoch run at every evaluation and ends at $$0.87$$ against $$0.95$$. Its entropy first rises to $$1.7$$ (steps $$9$$–$$14$$) and then falls to almost $$0$$ by step $$30$$: the policy becomes nearly deterministic. Then every group is all right or all wrong, most advantages are $$0$$, and learning stops. Sixteen clipped steps per batch still add up to a large change: the clip limits each token's incentive, not the policy's movement.
-   **One epoch is enough here.** At this learning rate, four minibatch steps already use the batch well, and the KL stays below $$0.006$$. It also costs less than half the time per step ($$34$$ seconds against $$73$$), because extra epochs are forward and backward passes over the whole batch.

The clip does its main job: it is the difference between a run that learns and one that is destroyed. It does not make more epochs free. On this task the batch is cheap to generate, so reusing it buys little, and language-model recipes often take only one or two passes per batch. The entropy panel shows both failures plainly, the explosion without the clip and the collapse with too many epochs, and it needs no held-out set.

## On CartPole {#cartpole}

On CartPole (a pole balanced on a cart, reward $$+1$$ per step; [described here](reinforce#cartpole)) the extra passes do pay, and the clip is what makes them safe.

**Setup.** [PPO](ppo-clip#several-passes-per-batch) on CartPole-v1 with the rollout and GAE code of the [actor–critic run](gae-experiment#cartpole).

-   Separate $$4\to64\to64\to\cdot$$ tanh networks; $$K=512$$ steps per batch; minibatches of $$64$$; $$\gamma=0.99$$, $$\lambda=0.95$$; Adam at $$3\times10^{-4}$$; gradient norm clipped to $$0.5$$; per-minibatch advantage normalization; $$150{,}000$$ steps; 3 seeds.
-   Three variants, differing in one thing each:
    -   **PPO:** clipped surrogate, $$\epsilon=0.2$$, $$10$$ epochs per batch;
    -   **no clip:** the plain surrogate, also $$10$$ epochs;
    -   **1 epoch:** the plain surrogate, one pass over each batch, so every step is nearly on-policy.

<figure id="fig:ppo-curves" markdown="1">

![Figure]({{ '/assets/figures/ppo-curves.png' | relative_url }})

<figcaption markdown="span">PPO on CartPole-v1 against the same updates without the clip, and with a single epoch per batch; 3 seeds each (10-episode moving average).</figcaption>
</figure>

|         | first 500-step episode | mean length, last 20k steps | median max KL     |
|:--------|:----------------------:|:---------------------------:|:-----------------:|
| PPO     |     8k / 21k / 19k     |       500 / 500 / 500       |     $$0.010$$     |
| no clip |     7k / 13k / 5k      |       240 / 380 / 500       | $$0.20$$–$$0.55$$ |
| 1 epoch |    35k / 41k / 25k     |       265 / 263 / 480       |    $$<0.001$$     |

(The last column is the median over updates of the largest approx-KL measured within one batch.)

**What the curves show.**

-   **Ten epochs without the clip learn fastest and then fall apart.** Reusing each batch ten times extracts much more from it, and all three no-clip seeds reach the cap early. But the policy then swings between good and bad, and two of three seeds end far below $$500$$. The KL per batch is $$20$$–$$50$$ times PPO's: each batch moves the policy far outside the region where its samples say anything reliable.
-   **One epoch is safe but slow.** The policy moves little per batch (KL below $$0.001$$), so no single update does damage, but it needs up to four times as many steps to first reach the cap, and in $$150$$k steps two seeds have not settled.
-   **PPO gets both.** Ten epochs of reuse, with the KL held near $$0.01$$, reach the cap early and stay there on every seed.

<figure id="fig:ppo-diag" markdown="1">

![Figure]({{ '/assets/figures/ppo-diag.png' | relative_url }})

<figcaption markdown="span">Diagnostics for seed 0. Left: the largest approx-KL measured within each batch (log scale). Right: the fraction of samples whose ratio left $$[0.8,1.2]$$ (for the no-clip variant this is measured, not enforced).</figcaption>
</figure>

PPO's KL stays near $$10^{-2}$$ and only a few percent of ratios leave the interval. Without the clip, a fifth to a quarter of all ratios leave it in a typical batch, and the KL is in the tenths from the first updates onward, long before the reward curve shows any trouble.

<div class="keyidea" markdown="1">

**Key idea**

The clip is what makes reusing a batch safe. Whether reuse is worth it depends on how expensive a batch is and how far each pass moves the policy: on CartPole ten clipped epochs win, on the language model one epoch was best.

</div>

**Its limits.** One seed per language-model run; a different learning rate would shift the best number of epochs. The KL, clip fraction and entropy are the signals to tune by.
