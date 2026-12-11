---
layout: "section"
lang: "en"
title: "The λ dial in practice"
slug: "gae-experiment"
permalink: "/gae-experiment"
---

[GAE](gae) showed the bias–variance trade-off of $$\lambda$$ on two decisions. Here we change only $$\lambda$$, first on a 0.5B language model, then on CartPole. The two give opposite answers, and the reason is the critic.

## On a language model

**Setup.** As in the [REINFORCE experiment](reinforce#experiment-reinforce-on-a-language-model): Qwen2.5-0.5B after SFT, percent problems, reward $$1$$ or $$0$$ at the last token, $$16$$ prompts $$\times$$ $$8$$ responses per step, $$40$$ steps. Only the advantage changes.

-   **The critic.** A small two-layer head ($$896\to256\to1$$) reads the policy's last hidden state at every token and outputs $$V_\psi(s_t)$$. Its input is detached, so the critic does not change the policy's weights. It starts at $$V_\psi=0.5$$ everywhere and is trained by Adam at $$10^{-4}$$ on the squared error to the GAE targets. This is the cheap version of a critic; PPO-RLHF uses a whole second model.
-   **The advantage.** $$\gamma=1$$, and [GAE](gae#eq:gae-rec) runs backwards over the tokens of each response.
-   **Two runs**, one seed each: $$\lambda=0.95$$, the usual default, and $$\lambda=1$$.

<figure id="fig:llm-gae" markdown="1">

![Figure]({{ '/assets/figures/llm-gae.png' | relative_url }})

<figcaption markdown="span">Token-level GAE on Qwen2.5-0.5B with the percent problems, $$\lambda=0.95$$ and $$\lambda=1$$, one seed each. Left: greedy accuracy on $$200$$ held-out problems. Right: mean batch reward.</figcaption>
</figure>

| test accuracy after step |  $$0$$   |  $$10$$  |  $$20$$  |  $$30$$  |  $$40$$  |
|:-------------------------|:--------:|:--------:|:--------:|:--------:|:--------:|
| $$\lambda=0.95$$         | $$0.68$$ | $$0.78$$ | $$0.90$$ | $$0.93$$ | $$0.96$$ |
| $$\lambda=1$$            | $$0.68$$ | $$0.89$$ | $$0.97$$ | $$0.97$$ | $$0.99$$ |

**What the curves show.** $$\lambda=1$$ is ahead at every evaluation and ends at $$0.99$$; $$\lambda=0.95$$ lags by about ten points at step $$10$$ and is still behind at step $$40$$. Two measured numbers explain it.

-   **The critic learned almost nothing.** Its *explained variance*, the fraction of the targets' variance that $$V_\psi$$ predicts, stayed between $$-0.15$$ and $$0.07$$ for the whole run: no better than a constant. Forty steps of $$128$$ responses, each a new sequence of prefixes, were not enough to learn which prefixes lead to right answers.
-   **With $$\lambda=0.95$$ the reward hardly reaches the start.** Responses are $$50$$–$$65$$ tokens long, and the weight of the final reward in the first token's advantage is $$0.95^{T-1}$$, which averaged $$0.06$$–$$0.10$$. The first tokens, where a response usually commits to a method ("divide by $$0.8$$" or "multiply by $$1.2$$"), got under a tenth of the signal; the rest of their advantage was the critic's noise.

With $$\lambda=1$$ the advantage is $$R-V_\psi(s_t)$$: every token sees the whole reward, and a critic that is nearly constant acts as a constant baseline. The run is then REINFORCE with a baseline, and it ends where the REINFORCE runs ended. This is the "wrong critic" row of the [GAE example](gae#gae-on-the-discount-prompt): when the critic is poor, $$\lambda<1$$ takes its bias and gains nothing in return.

## On CartPole {#cartpole}

On CartPole (a pole balanced on a cart, reward $$+1$$ per step, [described here](reinforce#cartpole)) the critic *can* be learned, and the result is the textbook one.

**Setup.** [A2C](a2c#the-algorithm) with [GAE](gae#eq:gae-rec) advantages.

-   Actor and critic are separate $$4\to64\to64\to\cdot$$ tanh networks; Adam at $$10^{-3}$$; $$\gamma=0.99$$; one update every $$K=128$$ steps; value weight $$0.5$$; no entropy bonus.
-   $$150{,}000$$ environment steps, 3 seeds per setting; only $$\lambda\in\{0,0.95,1\}$$ changes.
-   Because the rollout is cut every $$128$$ steps, even $$\lambda=1$$ bootstraps once, at the cut; inside the rollout it is the Monte Carlo advantage.

<figure id="fig:ac-curves" markdown="1">

![Figure]({{ '/assets/figures/ac-curves.png' | relative_url }})

<figcaption markdown="span">Actor–critic on CartPole-v1 with GAE, $$\lambda\in\{0,0.95,1\}$$, 3 seeds each (10-episode moving average). Dashed line: the 500-step cap.</figcaption>
</figure>

|                             | first 500-step episode | mean length, last 20k steps |
|:----------------------------|:----------------------:|:---------------------------:|
| $$\lambda=0$$ (A2C)         | never / never / never  |        104 / 96 / 68        |
| $$\lambda=0.95$$ (GAE)      |    29k / 19k / 32k     |       498 / 500 / 490       |
| $$\lambda=1$$               |    125k / 22k / 25k    |       469 / 489 / 473       |
| $$\lambda=0.95$$, limit bug |    29k / 19k / 32k     |       495 / 445 / 477       |

**What the curves show.**

-   **$$\lambda=0$$ never learns the task** in $$150$$k steps. A good CartPole state is worth almost $$100$$ (about a hundred discounted $$+1$$s to come), and with one-step targets that value can only travel backwards one state per update. Until it has, the critic is badly wrong almost everywhere, and every advantage carries that error.
-   **$$\lambda=1$$ learns, but noisily.** Its advantages ignore the critic's errors, but they carry the full randomness of each rollout, and the curves dip repeatedly after reaching the cap. One seed took $$125$$k steps to first reach it.
-   **$$\lambda=0.95$$ is the fastest and the most stable.** It uses real rewards for the near future, where the critic's errors would dominate, and the critic for the far future, where one noisy sample is worse than the critic.

**The time-limit bug.** The last row reruns $$\lambda=0.95$$ treating the cut at $$500$$ steps as failure. Learning up to the first $$500$$-step episode is unchanged, because no episode is truncated before then. After it, two of three seeds are less stable: every truncation teaches the critic that a perfectly good state is worth $$0$$. On a task whose episodes are usually truncated, such as a long agent trajectory cut at a turn limit, the damage is larger.

**And REINFORCE?** With the settings of [the REINFORCE page](reinforce#cartpole) (a smaller network and a ten times larger learning rate), REINFORCE first reaches $$500$$ steps after $$6$$k–$$14$$k environment steps: on CartPole it is not slower. CartPole episodes are short, rewards arrive every step, and a whole episode is cheap, the regime where Monte Carlo returns are good enough. The case for a critic grows with episode length and with how late the reward arrives.

<div class="keyidea" markdown="1">

**Key idea**

$$\lambda<1$$ pays off only when the critic is good. On CartPole it is, and $$\lambda=0.95$$ wins. On a language model with one reward at the end, the critic learned almost nothing, and $$\lambda=1$$ won.

</div>

**Its limits.** One seed per language-model run, and a cheap critic head rather than a full model. The next page asks whether a full critic does better on language, and why it is hard.
