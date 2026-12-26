---
layout: "section"
lang: "en"
title: "Summary"
slug: "policy-gradient-summary"
permalink: "/policy-gradient-summary"
---

-   [The policy gradient](policy-gradient) is $$\E[R\,\grad\log\pit(\bm a\given s_0)]$$: SFT on the model's own samples, each weighted by its reward. For a softmax, $$\partial J/\partial\theta_k=\pit(k)(\mu_k-J)$$.

-   [Noisy rewards](policy-gradient#when-the-reward-is-noisy), such as the verdicts of a noisy judge, leave the average update unchanged, so REINFORCE works from single random rewards. Each update is just noisier.

-   [A baseline](baselines) that does not depend on the sample keeps the gradient unbiased and cuts its variance; the best constant is close to the mean reward. With it, below-average samples are pushed down, so the model learns from its bad samples too. Without one, all-positive rewards reinforce whatever was sampled.

-   [Rejection sampling is REINFORCE](policy-gradient#rejection-sampling-as-reinforce) with weights in $$\{0,1\}$$ and no baseline: it never pushes wrong answers down and learns nothing from prompts it never solves.

-   [The policy gradient explores only through its own sampling](exploration): an answer is pushed up in proportion to how often the model writes it, so a correct answer the model rarely writes is hardly learned. Per-answer methods such as UCB and Thompson sampling explore more deliberately but need repeated answers, which a language model never produces. Watch the entropy: a sharpened policy stops exploring.

-   [With many prompts](many-prompts) the baseline should be per prompt, and how samples are averaged across prompts decides the total objective: pooling climbs the total pass rate, averaging within each prompt climbs the sum of log pass rates.
