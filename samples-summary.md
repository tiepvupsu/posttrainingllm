---
layout: "section"
lang: "en"
title: "Summary"
slug: "samples-summary"
permalink: "/samples-summary"
---

-   [Training samples](generation) are drawn at temperature $$1$$, from the same distribution the loss uses. The generator and the trainer can disagree slightly, and responses cut off at the length limit need a rule.

-   [Rejection sampling](rejection-sampling) (expert iteration, STaR, RAFT, ReST) fine-tunes the model on its own responses that pass a checker, and so can beat its demonstrations.

-   [One prompt with a reward per answer is a bandit](bandit). Rewards can be random, the learner sees only the reward of what it shows, and regret counts the reward lost while learning. The maximum of several averages is biased upward.

-   [The policy gradient](policy-gradient) is $$\E[R\,\grad\log\pit(\bm a\given s_0)]$$: SFT on the model's own samples, each weighted by its reward. For a softmax, $$\partial J/\partial\theta_k=\pit(k)(\mu_k-J)$$.

-   [A baseline](pg-baselines) that does not depend on the sample keeps the gradient unbiased; the best constant is close to the mean reward. Without one, all-positive rewards reinforce whatever was sampled.

-   [Rejection sampling is the policy gradient](rs-policy-gradient) with weights in $$\{0,1\}$$ and no baseline: it never pushes wrong answers down and learns nothing from prompts it never solves.

-   [Per-answer methods](exploration) (UCB, Thompson sampling) explore better on a small bandit but need repeated answers. The policy gradient needs no repeats and generalizes through the weights, but explores only through its own sampling.

-   [With many prompts](many-prompts) the baseline should be per prompt. Importance weights let samples from one policy evaluate another.
