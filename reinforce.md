---
layout: "section"
lang: "en"
title: "REINFORCE"
slug: "reinforce"
permalink: "/reinforce"
---

[Reward-to-go](reward-to-go) and [state baselines](state-baselines) give a less noisy weight for each action. This page assembles the pieces into an algorithm and runs it on a real language model, with and without a baseline. A control task, CartPole, shows the same effect more sharply.

## The algorithm

**REINFORCE with a learned baseline.** Given a policy $$\pit$$, a value network $$V_\psi$$, step sizes and a discount $$\gamma$$, repeat:

1.  **Roll out** a trajectory $$\tau=(s_0,a_0,r_0,\dots,s_T)$$ with $$a_t\sim\pit(\cdot\given s_t)$$.
2.  **Reward-to-go**, backwards from $$\hat R_T=0$$: $$\hat R_t\gets r_t+\gamma\hat R_{t+1}$$.
3.  **Advantage:** $$\hat A_t\gets\hat R_t-V_\psi(s_t)$$.
4.  **Losses:** $$\mathcal L_\pi=-\sum_t\hat A_t\log\pit(a_t\given s_t)$$ for the policy, $$\mathcal L_V=\frac1T\sum_t\big(V_\psi(s_t)-\hat R_t\big)^2$$ for the critic.
5.  **Step:** one Adam step on $$\mathcal L_\pi+\mathcal L_V$$.

On a language model the same loop runs on a batch of responses, and the baseline can be $$0$$, a batch mean, or a learned critic. Two implementation details are easy to get wrong.

-   **Detach the advantage.** Without `.detach()` on $$\hat A_t$$, the policy loss would push gradients into $$V_\psi$$ through $$\hat A_t$$ and train the critic on a meaningless objective. The critic is trained only by $$\mathcal L_V$$.
-   **Sum or mean over $$t$$.** The theorem sums over steps. Dividing by $$T$$ rescales the step size per episode and quietly down-weights long episodes. For language models, the analogous choice (normalizing by response length) biases models toward long wrong answers ([Liu and others 2025](#ref-liu2025drgrpo)).

## Experiment: REINFORCE on a language model

**Setup.**

-   **Model.** Qwen2.5-0.5B after [SFT](sft) on GSM8K, with LoRA adapters of rank $$16$$.
-   **Data.** The running example turned into a dataset: generated percent problems of four kinds (sale price, original price, a discount then a coupon, a markup), all with integer answers; $$2{,}000$$ for training and $$200$$ held out.
-   **Reward.** $$1$$ if the response ends in `#### <right answer>`, else $$0$$.
-   **Each step.** $$8$$ responses for each of $$16$$ prompts (temperature $$1$$, at most $$128$$ tokens), then one Adam step at $$5\times10^{-5}$$. $$40$$ steps in all.
-   **Weights.** With $$\gamma=1$$ and one reward at the end, every token of response $$i$$ gets the same weight $$R_i-b$$ ([reward-to-go](reward-to-go)).

Three runs differ only in the weight:

-   **no baseline, $$R\in\{0,1\}$$:** weight $$R_i$$;
-   **batch-mean baseline:** weight $$R_i-\bar R$$, with $$\bar R$$ the mean over all $$128$$ responses;
-   **no baseline, $$R\in\{1,2\}$$:** the same rewards plus $$1$$, so every weight is positive.

Each run is one seed and takes about $$25$$ minutes on a laptop GPU. Greedy accuracy on the held-out problems is measured every $$10$$ steps; the SFT model starts at $$0.68$$. With $$200$$ test problems an accuracy has a standard error of about $$0.03$$, so differences of a few points mean nothing.

<figure id="fig:llm-baselines" markdown="1">

![Figure]({{ '/assets/figures/llm-baselines.png' | relative_url }})

<figcaption markdown="span">REINFORCE on Qwen2.5-0.5B with the percent problems, one seed per setting. Left: greedy accuracy on $$200$$ held-out problems. Right: mean reward of each training batch (faint) and its $$5$$-step average.</figcaption>
</figure>

| test accuracy after step     |  $$0$$   |  $$10$$  |  $$20$$  |  $$30$$  |  $$40$$  |
|:-----------------------------|:--------:|:--------:|:--------:|:--------:|:--------:|
| no baseline, $$R\in\{0,1\}$$ | $$0.68$$ | $$0.91$$ | $$0.96$$ | $$0.96$$ | $$0.97$$ |
| batch-mean baseline          | $$0.68$$ | $$0.74$$ | $$0.92$$ | $$0.96$$ | $$0.98$$ |
| no baseline, $$R\in\{1,2\}$$ | $$0.68$$ | $$0.67$$ | $$0.73$$ | $$0.74$$ | $$0.91$$ |

**What the curves show.**

-   **Shifting every reward by $$+1$$ stalls learning.** The expected gradient is unchanged: adding a constant to every reward adds zero on average ([EGLP](pg-eglp#lem:eglp-state)). But now every sampled response is pushed up, right ones with weight $$2$$ and wrong ones with weight $$1$$, and only the small difference carries information. Test accuracy sits near $$0.73$$ for $$30$$ steps while the other two runs are above $$0.95$$.
-   **With $$0/1$$ rewards, no baseline already works.** A wrong response has weight $$0$$ and is ignored, so each update raises the probability of right responses only. This is [rejection sampling](rejection-sampling) done one gradient step at a time.
-   **The batch mean does not help here.** It is slower at step $$10$$ and level by step $$30$$. One seed cannot tell these two apart. With $$128$$ samples per batch the noise is already small, and unbiased estimators follow the same expected gradient.

So the baseline matters when the rewards carry an offset that says nothing about the action. With $$0/1$$ rewards the offset is small, and wrong responses are ignored rather than reinforced. A reward model's score has an arbitrary offset, and that is where the baseline earns its place.

## The same idea on CartPole {#cartpole}

The effect is easier to see on a small control task, where a run takes about a minute on a laptop CPU.

**CartPole.** A pole stands on a cart that moves along a track.

-   **State** $$s=(x,\dot x,\vartheta,\dot\vartheta)$$: cart position and velocity, pole angle and angular velocity.
-   **Actions:** push the cart left or right with $$10$$ N.
-   **Transitions:** a deterministic physics step of $$0.02$$ s. All randomness comes from the start state (each coordinate uniform on $$[-0.05,0.05]$$) and from the policy.
-   **Reward:** $$+1$$ per step. The episode *terminates* when $$\vert\vartheta\vert>12^\circ$$ or $$\vert x\vert>2.4$$, and is *truncated* at $$T=500$$.

With $$\gamma=0.99$$, a perfect episode has $$R(\tau)=(1-0.99^{500})/0.01\approx99.3$$. The reward says nothing about *how* to survive.

**Setup.** Policy and value networks $$4\to32\to\cdot$$ with tanh, Adam at $$10^{-2}$$, $$\gamma=0.99$$, one episode per update, 500 episodes, 3 seeds each.

<figure id="fig:cartpole-curves" markdown="1">

![Figure]({{ '/assets/figures/cartpole-curves.png' | relative_url }})

<figcaption markdown="span">REINFORCE on CartPole-v1 with and without a learned baseline, 3 seeds each (20-episode moving average). Dashed line: the 500-step cap.</figcaption>
</figure>

|                        | first 500-step episode | mean length, last 50 episodes |
|:-----------------------|:----------------------:|:-----------------------------:|
| baseline $$V_\psi(s)$$ |    123 / 143 / 126     |        497 / 469 / 496        |
| no baseline            |    150 / 197 / 192     |        487 / 146 / 344        |

With $$V_\psi$$, all three seeds reach the 500-step cap by episode 143 and end near 500. Without it, the first 500-step episode comes later and two of three seeds are still unstable at the end.

The failure without a baseline is *instability after success*. Every reward is $$+1$$, so every $$\hat R_t$$ is positive, and every action in every episode is reinforced, as in the [positive-reward bandit](pg-baselines#fig:bandit) and the $$R\in\{1,2\}$$ run above. Once the policy is good, one unlucky episode still pushes up all of its bad actions with weights near $$99$$, and the policy is knocked off the solution. With $$\hat A_t=\hat R_t-V_\psi(s_t)$$, a typical step of a good episode has $$\hat A_t\approx0$$, and the update is small.

**Watching it learn.** [The figure below](#fig:filmstrip) replays snapshots of one run (seed 0, with baseline) from the same start state and the same sampling noise. The snapshots survive 9, 51, 235, 500 and 500 steps.

<figure id="fig:filmstrip" markdown="1">

![Figure]({{ '/assets/figures/cartpole-filmstrip.png' | relative_url }})

<figcaption markdown="span">CartPole frames for policy snapshots after 0, 50, 100, 150 and 300 training episodes (rows) at fixed time steps (columns). Greyed panels: the episode had already ended.</figcaption>
</figure>

[The traces](#fig:traces) show how. The episode-100 policy already keeps the pole up, but lets the cart drift until it leaves the track at step 235. Later policies also hold the cart near the center. The reward never said "stay centered"; the policy discovered it because drifting ends episodes.

<figure id="fig:traces" markdown="1">

![Figure]({{ '/assets/figures/cartpole-traces.png' | relative_url }})

<figcaption markdown="span">Pole angle and cart position for the same five snapshots. Dashed lines are the failure limits ($$\pm12^\circ$$, $$\pm2.4$$).</figcaption>
</figure>

<div class="keyidea" markdown="1">

**Key idea**

REINFORCE is: roll out, compute $$\hat R_t$$, subtract a baseline, and step on $$-\sum_t\hat A_t\log\pit(a_t\given s_t)$$. A baseline matters most when rewards share an offset; without one, all-positive rewards reinforce every sampled action and destabilize a good policy.

</div>

**The vanilla method.** REINFORCE with a learned value baseline, one fresh batch per update.

**Its limits.**

-   **Each batch is used once.** Sampling is the expensive part, especially for a language model, and REINFORCE throws the samples away after one step. Reusing them needs [importance weights](many-prompts#evaluating-one-policy-with-anothers-samples) and a limit on how far the policy moves (PPO).
-   **$$\hat R_t$$ is one sampled future.** The weight is noisy even with a perfect critic. Using the critic for the future as well gives actor–critic methods and GAE.

## References

Liu, Zichen, and others. 2025. "Understanding R1-Zero-Like Training: A Critical Perspective." *arXiv Preprint arXiv:2503.20783*.
{: #ref-liu2025drgrpo .csl-entry}
