---
layout: "section"
lang: "en"
title: "Exploration in Policy Gradient"
slug: "exploration"
permalink: "/exploration"
---

The policy gradient learns only from the answers it samples. [Baselines](baselines) reduce its noise, but they do not change that. If the model never writes an answer, it never finds out how good that answer is. Trying answers to find out is called *exploration*. This page measures how much the policy gradient explores, and what happens when it stops exploring.

## Only sampled answers are reinforced

A REINFORCE step uses only the answers it sampled. A good answer that is rarely sampled rarely earns its reward, so it rises slowly, however good it is. [The exact gradient](policy-gradient#eq:softmax-exact) says the same about the average step. For the logit of answer $$k$$ it is

$$
\frac{\partial J}{\partial\theta_k}=\pit(k)\big(\mu_k-J(\theta)\big).
$$

The second factor says how good the answer is. The first says how often the model already writes it, and when that is near zero, so is the push.

<div class="example" markdown="1">

**Example: a correct answer the model rarely writes**

With the answer key and the SFT policy $$(0.5,0.3,0.2)$$, A's push is $$0.5(1-0.5)=0.25$$. Suppose instead the model gave A only $$1\%$$: $$\pit=(0.01,0.59,0.40)$$, so $$J=0.01$$. A's push is now $$0.01(1-0.01)\approx0.01$$, $$25$$ times smaller, although A is just as correct.

Sampling makes it worse. A batch of $$8$$ responses contains no A with probability $$0.99^8\approx0.92$$. In such a batch every reward is $$0$$, and so is the batch's mean reward. Whether we use no baseline or that mean, every weight $$R-b$$ is $$0$$: in $$92\%$$ of the batches the model learns nothing at all.

</div>

## Exploration by sampling

So the policy gradient explores only through its own sampling, which tries each answer in proportion to its probability. This has two consequences:

-   **Training samples at temperature $$1$$.** Greedy decoding returns the same answer every time and gives nothing to compare ([greedy decoding versus sampling](sampling#greedy-decoding-versus-sampling)).
-   **The starting model matters.** The policy gradient can sharpen what the model sometimes gets right, but it can hardly discover what the model almost never writes. So it learns least on the hardest prompts, where a correct answer is rare. That answer has to come from the starting model, which is why post-training starts from [SFT](sft).

## Trying every answer {#why-the-policy-gradient-carries-over}

Classic [bandit](policy-gradient#when-the-reward-is-noisy) algorithms, such as UCB and Thompson sampling, never stop exploring. Given enough rounds, they try every action again and again, the bad ones less and less often, so a good action is not abandoned after a few unlucky rewards.

This works with ten actions. It cannot work for a language model: with a vocabulary of $$150{,}000$$ tokens, there are $$150{,}000^{100}>10^{500}$$ possible responses of $$100$$ tokens, too many to try each one even once. A language model explores only by sampling from its own policy, so that policy must not collapse too early.

## Entropy collapse

A softmax policy sharpens whenever the updates push it, right or wrong. No answer's probability ever reaches exactly zero, but it can become so small that the answer is, in practice, never sampled again. Then the model learns nothing more about that answer, and nothing brings it back.

<div class="example" markdown="1">

**Example: sharpening under the noisy judge**

The [REINFORCE run on the noisy judge](policy-gradient#when-the-reward-is-noisy) ends at $$\pit\approx(0.987,0.009,0.004)$$. Its [entropy](entropy-kl#definitions) falls from $$1.03$$ nats at the SFT policy to $$0.08$$. Here that is what we want, because A has the highest pass rate. But the policy now writes B about once in a hundred tries and C once in two hundred, so if one of them were better after all, the model would take a long time to find out.

</div>

{% include practice.html notebook="policy_gradient" exercise="7" functions="miss_probability, entropy" %}

This is why RL for language models monitors the policy's entropy: a model whose entropy has collapsed has stopped discovering better answers.

**The basic recipe.** Start from a model that sometimes gets the answer right, sample at temperature $$1$$, and monitor the entropy.

**Its limits.** Nothing in this recipe steers exploration toward informative answers, and an answer the starting model almost never writes stays out of reach. The next chapter discusses a penalty for drifting from the starting model, which also keeps the policy from collapsing too fast. Before that, one piece of the setting is missing: everything so far used one prompt, and [the next page](many-prompts) moves to a whole training set.
