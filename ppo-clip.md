---
layout: "section"
lang: "en"
title: "PPO: the clipped ratio"
slug: "ppo-clip"
permalink: "/ppo-clip"
---

[TRPO](trpo) enforces the trust region exactly and expensively. PPO ([Schulman and others 2017](#ref-schulman2017)) enforces it roughly and cheaply, with first-order steps and minibatches, which is why it scales to language models.

## The clipped surrogate

Two ingredients come from before:

-   **the ratio** $$\rho_t(\theta)=\pit(a_t\given s_t)/\pi_{\theta_{\text{old}}}(a_t\given s_t)$$ between the policy being trained and the snapshot $$\pi_{\theta_{\text{old}}}$$ that collected the batch, as in the [surrogate](step-size#eq:surrogate);
-   **the advantage** $$\hat A_t$$, from [GAE](gae), computed once per batch.

PPO maximizes

$$
L^{\text{CLIP}}(\theta)=\E_t\Big[\min\big(\rho_t(\theta)\hat A_t,\ \mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\,\hat A_t\big)\Big], \label{eq:ppo-clip}
$$

with $$\epsilon$$ typically $$0.2$$. The first term is the surrogate. The second is the same with the ratio confined to $$[1-\epsilon,1+\epsilon]$$. Taking the smaller of the two makes the objective pessimistic.

<div class="derivation" markdown="1">

**Step by step: what the clip does, case by case**

1. **Positive advantage, $$\hat A_t>0$$.** The action was better than expected, so the update raises $$\rho_t$$. While $$\rho_t\le1+\epsilon$$ the two terms are equal and the gradient is the usual one. Once $$\rho_t>1+\epsilon$$, the clipped term $$(1+\epsilon)\hat A_t$$ is smaller and constant, so the gradient from this sample is $$0$$. The sample cannot push its action's probability more than $$20\%$$ above where it was.
2. **Negative advantage, $$\hat A_t<0$$.** The update lowers $$\rho_t$$. Once $$\rho_t<1-\epsilon$$, the clipped term $$(1-\epsilon)\hat A_t$$ is the smaller one (both are negative), constant, and the gradient is $$0$$.
3. **The ratio moved the wrong way.** If $$\hat A_t>0$$ but $$\rho_t<1-\epsilon$$ (other samples' updates lowered this action), the minimum picks the unclipped term $$\rho_t\hat A_t$$, and the gradient pulls $$\rho_t$$ back up. Likewise for $$\hat A_t<0$$ and $$\rho_t>1+\epsilon$$. The clip removes the incentive to go *further* in the helpful direction; it never removes the penalty for going the harmful way.

</div>

|                |  $$\rho_t<1-\epsilon$$  | $$1-\epsilon\le\rho_t\le1+\epsilon$$ |   $$\rho_t>1+\epsilon$$   |
|:---------------|:-----------------------:|:------------------------------------:|:-------------------------:|
| $$\hat A_t>0$$ | gradient (pull back up) |               gradient               |         **zero**          |
| $$\hat A_t<0$$ |        **zero**         |               gradient               | gradient (pull back down) |

## The clip on the running example

<div class="example" markdown="1">

**Example: two samples, a hundred small steps**

[GRPO's example](grpo#reusing-a-batch-the-ratio-and-the-clip) showed where each sample stops pushing its own answer. Here we follow the whole policy. The old policy is $$(0.5,0.3,0.2)$$ over A, B, C. A batch has two samples: A with $$\hat A=+1$$ and B with $$\hat A=-1$$. We take a hundred small gradient-ascent steps on the logits, first on the plain surrogate, then on [](#eq:ppo-clip).

**Without the clip** nothing stops the ascent: the policy ends at $$(0.98,0.01,0.02)$$. Two samples have made it almost deterministic.

**With the clip,** A's sample stops contributing once $$\pi(A)$$ passes $$1.2\times0.5=0.6$$, and B's once $$\pi(B)$$ drops below $$0.8\times0.3=0.24$$. The policy ends at $$(0.61,0.21,0.17)$$.

**The final ratios** are $$1.22$$ for A, but $$0.71$$ for B and $$0.87$$ for C.

-   B fell well below $$0.8$$ although its own sample stopped pushing at $$0.8$$: raising A's logit lowers every other probability through the softmax, so A's sample kept pushing B down until A's own ratio reached $$1.2$$.
-   C, which was not in the batch at all, moved too.

</div>

*In code:*

```python
old = np.array([0.5, 0.3, 0.2])      # pi_old over A, B, C
batch = [(0, +1.0), (1, -1.0)]       # (action, advantage)

def grad(z, clip, eps=0.2):          # d(surrogate)/d(logits)
    pi = np.exp(z) / np.exp(z).sum()
    g = np.zeros(3)
    for a, A in batch:
        rho = pi[a] / old[a]
        if clip and (rho > 1 + eps and A > 0
                     or rho < 1 - eps and A < 0):
            continue                 # clipped: no gradient
        g += A * rho * (np.eye(3)[a] - pi)
    return g, pi

for clip in [False, True]:
    z = np.log(old)
    for step in range(100):          # 100 small ascent steps
        g, pi = grad(z, clip)
        z += 0.1 * g
    print(f"clip={clip}: pi={pi}, ratios={pi / old}")
```

*Output:*

```
clip=False: pi=[0.98 0.01 0.02], ratios=[1.95 0.03 0.08]
clip=True: pi=[0.61 0.21 0.17], ratios=[1.22 0.71 0.87]
```

## What the clip does not guarantee

The example shows the general limitation. The clip removes the gradient of a sample whose ratio has left the interval, but the parameters are shared, so other samples keep moving that action's probability, and actions not in the batch move as well. PPO limits each sample's *incentive* to change the policy, not the change itself.

In practice the KL to $$\pi_{\theta_{\text{old}}}$$ stays small when the learning rate and number of passes are moderate, and implementations check it: if the measured KL exceeds a target (for example $$0.01$$–$$0.05$$), they stop the remaining passes for that batch (*early stopping*), or lower the learning rate.

## The KL-penalty variant

The PPO paper also proposed a penalty instead of a clip,

$$
L^{\text{KLPEN}}(\theta)=\E_t\big[\rho_t\hat A_t\big]-\beta_{\text{old}}\,\KL\big(\pi_{\theta_{\text{old}}}\,\Vert\,\pit\big),
$$

with $$\beta_{\text{old}}$$ adapted after each batch: doubled if the measured KL was above $$1.5$$ times a target, halved if it was below the target divided by $$1.5$$. It worked slightly worse than the clip in the paper's experiments and is rarely used on its own.

<div class="pitfall" markdown="1">

**Pitfall: two KL terms, two different jobs**

In PPO-RLHF there are two KLs.

-   **The penalty** $$\beta\,\KL(\pit\,\Vert\,\pi_{\text{ref}})$$ of the [KL-regularized objective](kl-objective) is part of the *goal*: it keeps the final policy near the SFT model over the whole run.
-   **The clip** (or $$\beta_{\text{old}}$$) limits the *step*: it keeps each update near $$\pi_{\theta_{\text{old}}}$$, the policy of a moment ago, so the batch stays valid.

Changing one does not do the job of the other.

</div>

## Several passes per batch

Collecting a batch is expensive; for a language model, generation is most of the cost. PPO reuses each batch: it shuffles it into minibatches and takes gradient steps for $$E$$ *epochs*, full passes over the batch (typically $$3$$–$$10$$ in control, $$1$$–$$4$$ for language models). After the first minibatch step the policy is no longer $$\pi_{\theta_{\text{old}}}$$, so later steps are *off-policy*: they use samples from an older policy. The ratio $$\rho_t$$ corrects for that, and the clip stops the correction from being exploited. More epochs extract more from each batch but drift further; without the clip, as [the experiment](ppo-experiment) shows, the drift wins.

**PPO with clipped surrogate and GAE.** Given an actor $$\pit$$, a critic $$V_\psi$$, a rollout length $$K$$, $$E$$ epochs, minibatch size $$M$$ and clip $$\epsilon$$, repeat:

1.  **Snapshot and roll out.** Set $$\theta_{\text{old}}\gets\theta$$. Run $$\pi_{\theta_{\text{old}}}$$ for $$K$$ steps; store $$(s_t,a_t,r_t,\text{end}_t)$$ and $$\log\pi_{\theta_{\text{old}}}(a_t\given s_t)$$.
2.  **Advantages.** Compute $$\hat A_t$$ by [GAE](gae#eq:gae-rec) and critic targets $$y_t=\hat A_t+V_\psi(s_t)$$.
3.  **For each of $$E$$ epochs, for each minibatch $$B$$ of size $$M$$:**
    1.  normalize $$\hat A_t$$ within $$B$$ to mean $$0$$ and standard deviation $$1$$;
    2.  $$\mathcal L\gets-\frac1M\sum_{t\in B}\min\big(\rho_t\hat A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)+c_V\frac1M\sum_{t\in B}(V_\psi(s_t)-y_t)^2$$;
    3.  clip the gradient norm, and take one Adam step on $$\theta$$ and $$\psi$$.

<div class="keyidea" markdown="1">

**Key idea**

PPO maximizes $$\min(\rho\hat A,\mathrm{clip}(\rho,1\pm\epsilon)\hat A)$$: a sample stops pushing its action once the ratio has moved $$\epsilon$$ in the helpful direction. This lets each batch be reused for several passes with first-order steps. It limits each sample's incentive, not the policy change itself.

</div>

**The vanilla method.** PPO as above, $$\epsilon=0.2$$, a few epochs, with the measured KL as a guard.

**Its limits.** The clip does not bound the KL, so too many epochs or too high a learning rate still move the policy too far, and much of PPO's behavior depends on implementation details around it. The next page lists them.

## References

Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. "Proximal Policy Optimization Algorithms." *arXiv Preprint arXiv:1707.06347*.
{: #ref-schulman2017 .csl-entry}
