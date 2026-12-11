---
layout: "section"
lang: "en"
title: "Implementation details and diagnostics"
slug: "ppo-details"
permalink: "/ppo-details"
---

[PPO](ppo-clip#several-passes-per-batch) is the algorithm on paper. Careful studies found that much of PPO's reported advantage over other methods came from implementation choices around it ([Engstrom and others 2020](#ref-engstrom2020); [Andrychowicz and others 2021](#ref-andrychowicz2021)). This page lists the ones that matter and the numbers to watch.

## The choices that matter

-   **Advantage normalization.** Rescale $$\hat A_t$$ in each minibatch to mean $$0$$ and standard deviation $$1$$. This makes the step size independent of the reward's scale, which otherwise changes the effective learning rate by orders of magnitude between tasks, and between early and late training. Subtracting the mean is another baseline; dividing by the standard deviation reweights batches, the same trade-off as [GRPO's](grpo#prop:group) $$1/\hat\sigma$$.
-   **Gradient clipping.** Clip the global gradient norm (to $$0.5$$ in most PPO code). One unusual minibatch, for example with a very negative advantage on an action that had tiny probability, can otherwise produce a huge step.
-   **Value-function clipping.** Many implementations also clip the critic's change, using $$\max\big((V_\psi-y)^2,(V_{\text{old}}+\mathrm{clip}(V_\psi-V_{\text{old}},-\epsilon,\epsilon)-y)^2\big)$$. The evidence is mixed: it was found to help little or to hurt. It is safe to leave off.
-   **Observation and reward normalization.** In control tasks, running estimates of the mean and variance of the observations and of the returns rescale both. The language-model counterpart is normalizing ("whitening") the [reward model's](reward-model) scores, whose offset and scale are arbitrary.
-   **Learning rate and epochs.** Together with $$\epsilon$$, these two set how far each batch moves the policy. Too many epochs or too high a learning rate and the clip fraction and KL rise; the fix is fewer epochs or KL early stopping.

## Four numbers to watch

1.  **Approx-KL.** $$\KL(\pi_{\theta_{\text{old}}}\Vert\pit)$$ on the batch, estimated by the mean of $$(\rho_t-1)-\log\rho_t$$: the [$$k_3$$ estimator](kl-estimators#eq:k1k3) with the old policy as the reference. Healthy runs stay around $$0.01$$–$$0.02$$ per update; values near $$0.1$$ or more mean the step left the trust region.
2.  **Clip fraction.** The fraction of samples whose ratio is outside $$[1-\epsilon,1+\epsilon]$$. A few percent up to about $$0.2$$ is typical; much higher means most samples have stopped contributing gradient and the policy is being moved by the rest.
3.  **Explained variance.** $$1-\mathrm{Var}(y_t-V_\psi(s_t))/\mathrm{Var}(y_t)$$: how much of the target the critic predicts. Near $$1$$ is good; near or below $$0$$ means the advantages are mostly the critic's noise. It is meaningless when the targets barely vary, as on CartPole once every episode hits the cap.
4.  **Entropy.** The average entropy of $$\pit(\cdot\given s_t)$$. It should fall slowly. A sudden drop to near zero is the [collapse](step-size#a-step-too-far); for language models it shows up as every sample in a group being the same.

<div class="example" markdown="1">

**Example: the diagnostics on a batch of four**

After a few epochs on one batch, four samples have ratios $$\rho=(1.10,\ 0.95,\ 1.30,\ 0.70)$$, with $$\epsilon=0.2$$.

**Approx-KL.** The $$k_3$$ terms $$(\rho-1)-\ln\rho$$ are $$(0.005,\ 0.001,\ 0.038,\ 0.057)$$, with mean $$0.025$$: a little above the healthy band.

**Clip fraction.** Two of the four ratios ($$1.30$$ and $$0.70$$) are outside $$[0.8,1.2]$$: a clip fraction of $$0.5$$, far too high. Fewer epochs or a smaller learning rate is the fix.

**Explained variance.** The critic predicts $$V_\psi=(0.8,\ 0.3,\ 0.6,\ 0.1)$$ for targets $$y=(1,\ 0,\ 1,\ 0)$$. The residuals $$(0.2,-0.3,0.4,-0.1)$$ have mean $$0.05$$ and variance $$0.075-0.05^2=0.0725$$, against $$\mathrm{Var}(y)=0.25$$. So the explained variance is $$1-0.0725/0.25=0.71$$: the critic is useful.

</div>

*In code:*

```python
rho = np.array([1.10, 0.95, 1.30, 0.70])
k3 = (rho - 1) - np.log(rho)
print("k3 terms", k3.round(3), "approx-KL", round(k3.mean(), 3))
print("clip fraction", np.mean(np.abs(rho - 1) > 0.2))
V, y = np.array([0.8, 0.3, 0.6, 0.1]), np.array([1.0, 0, 1, 0])
print("explained variance", round(1 - np.var(y - V) / np.var(y), 2))
```

*Output:*

```
k3 terms [0.005 0.001 0.038 0.057] approx-KL 0.025
clip fraction 0.5
explained variance 0.71
```

<div class="pitfall" markdown="1">

**Pitfall: watching only the reward**

A rising reward curve says nothing about whether the run is about to collapse. The KL and clip fraction usually move first: in both runs of [the experiment](ppo-experiment), the variant without the clip shows a KL several times larger than PPO's from the first batch, before its reward drops. Log all four, every update.

</div>

[Huang and others 2022](#ref-huang2022ppo37) catalogue thirty-seven implementation details of the reference PPO code, each with a clean single-file implementation.

**Its limits.** These are rules of thumb tuned mostly on control tasks. Which of them carry over to language models is an empirical question; the next page tests the most basic one, the clip.

## References

Andrychowicz, Marcin, Anton Raichuk, Piotr Stańczyk, Manu Orsini, Sertan Girgin, Raphaël Marinier, Léonard Hussenot, et al. 2021. "What Matters for on-Policy Deep Actor-Critic Methods? A Large-Scale Study." In *International Conference on Learning Representations*.
{: #ref-andrychowicz2021 .csl-entry}

Engstrom, Logan, Andrew Ilyas, Shibani Santurkar, Dimitris Tsipras, Firdaus Janoos, Larry Rudolph, and Aleksander Madry. 2020. "Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO." In *International Conference on Learning Representations*.
{: #ref-engstrom2020 .csl-entry}

Huang, Shengyi, Rousslan Fernand Julien Dossa, Antonin Raffin, Anssi Kanervisto, and Weixun Wang. 2022. "The 37 Implementation Details of Proximal Policy Optimization." In *ICLR Blog Track*.
{: #ref-huang2022ppo37 .csl-entry}
