---
layout: "section"
lang: "en"
title: "Summary"
slug: "preferences-summary"
permalink: "/preferences-summary"
---

-   [RLHF](rlhf) is SFT, then a reward model learned from human comparisons, then the KL-regularized RL loop with that reward. RLHF names a reward source; PPO and GRPO are optimizers.

-   [The reward model](reward-model) is the SFT network with a one-number head, trained with the Bradley–Terry loss $$-\log\sigma(r_\phi(\bm a_w)-r_\phi(\bm a_l))$$. Only score differences matter. It is frozen during RL and refreshed in rounds.

-   [RL against a learned reward](rlhf-hacking) reaches accuracy $$0.78$$ on the discount prompt at $$\beta=1$$ from preferences alone, but it optimizes the reward model, errors included: in a small experiment, test accuracy fell from $$28.5\%$$ to $$11\%$$ while the learned reward rose.

-   [PPO-based RLHF](rlhf-cost) holds four large models; GRPO drops the critic, RLVR the reward model, DPO the reward model and the sampling.

-   [DPO](dpo) replaces the reward with $$\beta\log(\pit/\pi_{\text{ref}})$$ in the reward-model loss: the same target as RLHF, no reward model, no sampling, but only offline data. IPO, KTO, ORPO and SimPO fix its weaknesses.

-   [AI feedback](ai-feedback) and Constitutional AI replace human labels with a model's judgments, and inherit the judge's biases: a judge that likes confident answers left accuracy at $$0.51$$.

-   [Distillation](distillation) copies a strong teacher into a cheap student; [best-of-$$N$$](best-of-n) trades training for inference compute, $$\text{pass@}N=1-(1-p)^N$$, and suffers the winner's curse with a learned scorer.

-   [Real recipes](recipes) stack these stages. RL can exceed its demonstrations because it optimizes outcomes, uses the gap between judging and producing, and learns from its own failures, but only within what the policy can sample.
