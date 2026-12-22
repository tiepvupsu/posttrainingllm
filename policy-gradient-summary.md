---
layout: "section"
lang: "en"
title: "Summary"
slug: "policy-gradient-summary"
permalink: "/policy-gradient-summary"
---

-   [The policy gradient](policy-gradient) is $$\E[R\,\grad\log\pit(\bm a\given s_0)]$$: SFT on the model's own samples, each weighted by its reward. For a softmax, $$\partial J/\partial\theta_k=\pit(k)(\mu_k-J)$$.

-   [A baseline](pg-baselines) that does not depend on the sample keeps the gradient unbiased; the best constant is close to the mean reward. With it, below-average samples are pushed down, so the model learns from its bad samples too. Without one, all-positive rewards reinforce whatever was sampled.

-   [Rejection sampling is the policy gradient](rs-policy-gradient) with weights in $$\{0,1\}$$ and no baseline: it never pushes wrong answers down and learns nothing from prompts it never solves.

-   [Per-answer methods](exploration) (UCB, Thompson sampling) explore better on a small bandit, measured by regret, the reward lost while learning, but need repeated answers. The maximum of several averages is biased upward. The policy gradient needs no repeats and generalizes through the weights, but explores only through its own sampling.

-   [With many prompts](many-prompts) the baseline should be per prompt. Importance weights let samples from one policy evaluate another.
