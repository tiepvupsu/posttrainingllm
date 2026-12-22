---
layout: "section"
lang: "en"
title: "Policy Gradients over Many Steps"
slug: "pg-many-steps"
permalink: "/pg-many-steps"
---

[The previous chapter](rl-basics) let each token be an action, and defined the value of being partway through a response and the advantage of each choice. It did not say how to train a policy with them. In Part I, the [policy gradient](policy-gradient) did the training, but only for a single action with a single reward.

This chapter derives the policy gradient again for a whole sequence of actions. The idea stays the same: raise the log-probability of each action in proportion to how good it was. What changes is that each action can now have its own weight, and most of the chapter is about choosing weights that make the gradient less noisy without changing its average. The end of the chapter brings the result back to language models, where PPO, RLOO and GRPO turn out to be the same estimator with different weights.

The chapter follows Part 3 of OpenAI's *Spinning Up*, "Intro to Policy Optimization" ([Achiam 2018](#ref-achiam2018spinningup)), and proves the results it states without proof.

## References

Achiam, Joshua. 2018. "Spinning up in Deep Reinforcement Learning." <https://spinningup.openai.com>.
{: #ref-achiam2018spinningup .csl-entry}
