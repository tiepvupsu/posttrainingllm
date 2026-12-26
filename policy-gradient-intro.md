---
layout: "section"
lang: "en"
title: "The Policy Gradient"
slug: "policy-gradient-intro"
permalink: "/policy-gradient-intro"
---

[Rejection sampling](rejection-sampling) showed that a model can improve on its own samples: score them with a checker, keep the ones that pass, fine-tune on those. The samples that fail are thrown away. Can we also learn from the bad samples?

This chapter derives the *policy gradient*, which does: it raises the probability of samples that do better than average and lowers the probability of those that do worse. Rejection sampling turns out to be a special case of it, and every RL method in the later chapters builds on top of it.

**Why "policy"?** In reinforcement learning (RL), a *policy* is the rule that chooses what to do: in each *state*, it gives every possible *action* a probability. A language model is such a rule. The state is the prompt and the text written so far, the action is what the model writes next, and the model gives each possibility a probability. So in RL the model is called a policy, written $$\pit$$ ([the next-token model](next-token#logits-softmax-and-the-policy)). The *policy gradient* is the gradient of the policy's expected reward with respect to its weights $$\theta$$: it tells us how to change the model so that it earns more reward.
