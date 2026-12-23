---
layout: "section"
lang: "en"
title: "Learning from the Model's Own Samples"
slug: "samples"
permalink: "/samples"
---

SFT can only copy its demonstrations ([What SFT learns](sft#what-sft-learns-the-demonstrator)). This chapter lets the model learn from its own attempts, scored by a checker or by users, and builds the policy gradient that every later method uses.

**The story of this chapter.**

1.  **[Sampling responses for training](generation).** The samples must come from the distribution the loss uses, so they are drawn at temperature $$1$$, and responses cut off at the length limit need a rule.

2.  **[Rejection sampling](rejection-sampling).** Add a checker, such as an answer key or unit tests. The model attempts each prompt several times and is fine-tuned on the attempts that pass. It is SFT on the model's own successes, and it can beat the demonstrations.

3.  **[One prompt as a bandit](bandit).** One prompt, a few possible answers and a reward for the answer shown is a *bandit*. Rewards can be random, so we judge a learner by how much reward it loses while it learns.

4.  **[The policy gradient](policy-gradient).** The log-derivative trick turns "raise the expected reward" into a gradient we can estimate from samples. The simplest algorithm, REINFORCE, is SFT on the model's own samples weighted by their reward.

5.  **[Baselines](pg-baselines).** Subtracting a baseline from the reward keeps the gradient unbiased and makes it far less noisy.

6.  **[Rejection sampling is a policy gradient](rs-policy-gradient).** It is REINFORCE with no baseline, which explains what it optimizes and what it leaves on the table.

7.  **[Exploration](exploration).** The policy gradient learns only from what it samples. Methods that keep a score per answer explore better, but they need the same answer to come up again and again, which a language model never does.

8.  **[Many prompts](many-prompts).** The best answer and the right baseline depend on the prompt. Data sampled from one policy can still evaluate another, through an importance weight.

The chapter ends with a working policy gradient for language models, but with no safeguard against moving the model too far. The next chapter adds one.

**The running example.** The [discount prompt](next-token#running-example) with answers A (correct), B and C, starting from the SFT model's probabilities $$(0.5,0.3,0.2)$$. The answer key's reward is $$R=(1,0,0)$$; from [the bandit page](bandit#the-setting) on, users' thumbs-up give a noisier one, with rates $$\mu=(0.7,0.5,0.2)$$.
