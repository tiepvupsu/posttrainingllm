---
layout: "section"
lang: "en"
title: "Baselines that depend on the state"
slug: "state-baselines"
permalink: "/state-baselines"
---

[Reward-to-go](reward-to-go) removed the past from each action's weight. The second improvement subtracts a baseline that depends on the state: the multi-step version of the [constant baseline](pg-baselines) of Part I.

## Any function of the state is allowed

By [EGLP at a state](pg-eglp#lem:eglp-state) with $$f(h_t)=b(s_t)$$, any function of the state, or of the whole history up to $$s_t$$, can be subtracted from the reward-to-go without changing the expected gradient:

$$
\grad J(\pit)=\E_{\tau\sim\pit}\Big[\sum_{t}\grad\log\pit(a_t\given s_t)\,\big(\hat R_t-b(s_t)\big)\Big] \label{eq:pg-baseline}
$$

(with $$\gamma=1$$, or with the factor $$\gamma^t$$ dropped as in practice). The baseline may depend on anything fixed before $$a_t$$ is drawn, and on nothing that depends on $$a_t$$ or later.

## The best baseline

<div class="theorem theorem-proposition" id="prop:bstar-state" markdown="1">

**Proposition (Best per-state baseline)**

Fix a state $$s$$ and consider the one-step term $$\hat g=(\hat R-b)\,\grad\log\pit(a\given s)$$ with $$a\sim\pit(\cdot\given s)$$ and $$\hat R$$ a sampled reward-to-go. Its total variance is smallest for

$$
b^\star(s)=\frac{\E_a\big[\,\|\grad\log\pit(a\given s)\|^2\,Q^\pi(s,a)\,\big]}{\E_a\big[\,\|\grad\log\pit(a\given s)\|^2\,\big]},
$$

which equals $$V^\pi(s)$$ when $$\|\grad\log\pit(a\given s)\|^2$$ is the same for every $$a$$.

</div>
<div class="derivation" markdown="1">

**Step by step: the best per-state baseline**

1. **Same as the constant case.** At a fixed state this is the [optimal constant baseline](pg-baselines#prop:bstar), with the reward replaced by $$\hat R$$.
2. **Average out the future.** The proof there uses $$\E[\hat R\,\|\psi\|^2]$$ with $$\psi=\grad\log\pit(a\given s)$$. Conditioning on $$a$$, $$\E[\hat R\given s,a]=Q^\pi(s,a)$$ ([action value](values)), which gives the numerator.
3. **Equal score norms.** If $$\|\psi(a)\|^2=c$$ for all $$a$$, then $$b^\star=\E_a[Q^\pi(s,a)]=V^\pi(s)$$ by [the identity](values#eq:vq) $$V^\pi=\E_a[Q^\pi]$$.

</div>

So the standard choice is $$b(s_t)=V^\pi(s_t)$$, the expected return from $$s_t$$. It is unknown, so it is approximated by a network $$V_\psi$$ (the *critic*) trained by regression on the sampled returns:

$$
\min_\psi\ \E\big[(V_\psi(s_t)-\hat R_t)^2\big].
$$

Two things make this safe.

-   **Any $$V_\psi$$ keeps the gradient unbiased.** A poor critic costs noise, never correctness.
-   **It removes what the state already explains.** $$\hat R_t-V_\psi(s_t)$$ is how much better this episode went than expected from here. In [CartPole](reinforce#cartpole), where the reward is $$+1$$ for every step the pole stays up, a state with the pole at $$10^\circ$$ and falling has a low return whichever action is taken. That low return says nothing about the action, and the baseline removes it.

<div class="example" markdown="1">

**Example: advantage in CartPole**

Late in training, from a state where the critic predicts $$V_\psi(s_t)=45$$, one episode achieves $$\hat R_t=40$$ and another $$\hat R_t=52$$.

-   **With the baseline.** The weights are $$40-45=-5$$ and $$52-45=+7$$: the first action is made slightly less likely, the second slightly more.
-   **Without it.** Both actions are pushed up, by $$40$$ and $$52$$. The policy mostly learns that being in this state is good, which it cannot change.

</div>

## In a language model

The prompt plays the role of the falling pole. With $$b(s_0)=V(s_0)$$, the pass rate, a correct response earns $$1-0.9=+0.1$$ on a prompt the model solves $$90\%$$ of the time and $$1-0.1=+0.9$$ on one it solves $$10\%$$ of the time: the [per-prompt baseline](many-prompts#one-baseline-per-prompt) of Part I, now seen as the value of the first state. [GRPO and RLOO](grpo) estimate this $$V(s_0)$$ from the other samples for the same prompt. A PPO critic estimates it, and $$V(s_t)$$ for every prefix, with a network.

<div class="keyidea" markdown="1">

**Key idea**

Weight each action by $$\hat R_t-b(s_t)$$. Any baseline of the state keeps the gradient unbiased; the value $$V^\pi(s_t)$$ is close to the best one, and a learned critic approximates it.

</div>

**The vanilla method.** REINFORCE with a learned value baseline: fit $$V_\psi$$ to $$\hat R_t$$ by regression, and weight each score by $$\hat R_t-V_\psi(s_t)$$.

**Its limits.** $$\hat R_t$$ is one sampled future, so the weight is still noisy even with a perfect critic; and a critic for a language model is a second LLM-sized network. Better estimates of the advantage, which use the critic for the future as well, come in the actor–critic chapter.
