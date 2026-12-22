---
layout: "section"
lang: "en"
title: "The five ideas behind every method"
slug: "companion-ideas"
permalink: "/companion-ideas"
---

Every method in the companion is built from the same five pieces. Each is one equation.

## A response's log-probability is a sum over tokens

$$
\log\pit(\bm a\given s_0)=\sum_{t=0}^{T-1}\log\pit(a_t\given s_t) \label{eq:seq-logprob}
$$

<div class="llmlink" markdown="1">

**In words**

The model writes one token at a time, so the probability of the whole response is the product of the probabilities of its tokens, and the log turns the product into a sum. Anything that raises $$\log\pit(\bm a\given s_0)$$ raises every token of $$\bm a$$ a little. This is why a single score for a whole response can train a token-level model, and also why long responses get more total push than short ones unless the loss divides by length.

</div>

In the book: [The next-token model](next-token), [Sampling responses for training](training-samples).

## The policy gradient: SFT on your own samples, weighted

$$
\grad J(\theta)=\E_{\bm a\sim\pit(\cdot\given s_0)}\Big[\big(R(s_0,\bm a)-b\big)\,\grad\log\pit(\bm a\given s_0)\Big] \label{eq:pg}
$$

<div class="llmlink" markdown="1">

**In words**

$$J$$ is the average reward of the model's answers. To increase it: sample a response from the model, score it, and take the SFT gradient on that response (the term $$\grad\log\pit$$), multiplied by how much better than expected it did ($$R-b$$). A response better than the baseline $$b$$ becomes more likely; a worse one becomes less likely. The reward itself is never differentiated, so it can be any program, a human, or a model.

</div>

The baseline $$b$$ may be any number that does not depend on the sampled response. Subtracting it changes the variance, not the average, because $$\E[\grad\log\pit]=0$$: the score function averages to zero. The best constant is close to the mean reward. Without a baseline, if all rewards are positive, everything sampled gets pushed up and the model locks onto whatever it happened to sample first.

In the book: [The policy gradient](policy-gradient), [Baselines](pg-baselines), and for many steps [The policy gradient for a trajectory](pg-derive).

## The advantage: better than what?

$$
A=R-b,\qquad\text{or per token}\qquad A_t=\hat R_t-V_\psi(s_t) \label{eq:advantage}
$$

<div class="llmlink" markdown="1">

**In words**

The advantage is the reward minus an estimate of what this prompt, or this partial response, normally earns. The methods differ mostly in how they choose that estimate:

-   the batch mean (the basic loop);
-   the mean of $$G$$ answers to the same prompt (GRPO), or the mean of the other $$G-1$$ (RLOO);
-   a learned critic $$V_\psi(s_t)$$ that predicts the final reward from a partial response (PPO).

A group or batch baseline gives one advantage to every token of a response. A critic can give each token its own, at the cost of training another network.

</div>

In the book: [Many prompts](many-prompts), [Value functions and advantages](values), [Generalized advantage estimation](gae).

## The KL penalty, and where it leads

$$
\max_{\pit}\ \E\big[r(s_0,\bm a)\big]-\beta\,\KL\big(\pit\,\|\,\pi_{\text{ref}}\big) \label{eq:kl-objective}
$$

$$
\pi^\star(\bm a\given s_0)=\frac{1}{Z(s_0)}\,\pi_{\text{ref}}(\bm a\given s_0)\,e^{r(s_0,\bm a)/\beta} \label{eq:kl-optimum}
$$

<div class="llmlink" markdown="1">

**In words**

Maximize reward, but pay $$\beta$$ for every unit of drift away from the reference model. The best policy under this trade is the reference itself, with each response's probability multiplied by $$e^{r/\beta}$$ and renormalized. Three consequences:

1.  $$\beta$$ is the exchange rate between reward and drift; a small $$\beta$$ chases reward harder.
2.  A response the reference never produces ($$\pi_{\text{ref}}=0$$) stays at zero, so RL reweights what the model can already do.
3.  This is a reverse KL, which is *mode-seeking*: it concentrates on the best answers. SFT minimizes a forward KL, which is *mass-covering*: it spreads over everything in the data.

</div>

The KL is estimated per token from the model's own samples, with two standard estimators:

$$
k_1=\log\frac{\pit(a_t\given s_t)}{\pi_{\text{ref}}(a_t\given s_t)},\qquad
k_3=\frac{\pi_{\text{ref}}(a_t\given s_t)}{\pit(a_t\given s_t)}-1-\log\frac{\pi_{\text{ref}}(a_t\given s_t)}{\pit(a_t\given s_t)} \label{eq:k1-k3}
$$

Both average to the true KL. $$k_1$$ can be negative on a single token; $$k_3$$ never is and has lower variance. The rule: $$k_1$$ goes *into the reward* (PPO-RLHF); $$k_3$$ goes *into the loss* (GRPO). Putting $$k_1$$ in the loss is a bug: its expected gradient is zero.

On the running example with the answer key, the optimum [](#eq:kl-optimum) reaches $$0.73$$ at $$\beta=1$$ and $$0.95$$ at $$\beta=1/3$$.

In the book: [The KL-regularized objective](kl-objective), [Forward versus reverse KL](forward-reverse-kl), [Where the objective ends up](kl-optimum), [Estimating the KL from samples](kl-estimators).

## Reusing a batch: the importance ratio and the clip

$$
\rho_t=\frac{\pit(a_t\given s_t)}{\pi_{\theta_{\text{old}}}(a_t\given s_t)},\qquad
L^{\text{CLIP}}=\E_t\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\big)\Big] \label{eq:clip}
$$

<div class="llmlink" markdown="1">

**In words**

Sampling is the expensive part, so we want several gradient steps per batch. After the first step the model has changed, but the batch was sampled by the old model; the ratio $$\rho_t$$ corrects for this by up-weighting tokens the new model likes more. The clip says: once a token's probability has moved by a factor $$1\pm\epsilon$$ in the helpful direction, stop pushing it. The $$\min$$ makes it one-sided: moves in the harmful direction are never clipped away, so they can still be undone.

</div>

The clip limits each sample's *incentive*, not the policy change: shared weights still move tokens that were clipped or never sampled. Monitor the KL between the old and new policy and stop the epoch early if it grows. A batch from a different sampler (an inference engine, an older checkpoint) needs the same correction; with per-token ratios the variance stays manageable, with a product over a whole response it explodes.

In the book: [Why step size is the real problem](step-size), [PPO: the clipped ratio](ppo-clip), [Importance sampling for a whole response](is-revisited), [Truncated importance weights](truncated-is).
