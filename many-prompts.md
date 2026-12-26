---
layout: "section"
lang: "en"
title: "Policy Gradient over Many Prompts"
slug: "many-prompts"
permalink: "/many-prompts"
---

So far the setting had [one prompt](policy-gradient#the-goal). A training set has many, and both the best answer and the right [baseline](baselines) depend on the prompt. This page extends REINFORCE with a baseline to a whole training set.

## Easy and hard prompts

Take two prompts and a pass/fail checker. On the easy prompt the model passes $$90\%$$ of the time, on the hard one $$10\%$$. A pass on the easy prompt is expected. A pass on the hard prompt is a discovery, and the model should learn more from it.

A single baseline cannot tell the two apart. If both prompts are equally common, the average reward is $$0.5$$, and either pass gets the same weight, $$1-0.5=0.5$$. The fix is to compare each reward with what the model usually earns *on that prompt*. To check that this is allowed, we write down the objective for many prompts and derive its gradient.

## The expected reward over prompts {#the-contextual-bandit}

Draw a prompt $$s_0$$ from a distribution $$d(s_0)$$, such as a uniform choice from the training set, and let the model write a response $$\bm a\sim\pit(\cdot\given s_0)$$ with reward $$R$$. Let $$J_{s_0}(\theta)$$ be the expected reward on prompt $$s_0$$, the objective of the previous pages. The new objective is its average over prompts:

$$
J(\theta)=\E_{s_0\sim d}\big[J_{s_0}(\theta)\big],\qquad
J_{s_0}(\theta)=\E_{\bm a\sim\pit(\cdot\given s_0)}[R].
$$

On the two prompts above, $$J=0.5(0.9)+0.5(0.1)=0.5$$.

In reinforcement learning, this setting is called a *contextual bandit*: a [bandit](policy-gradient#when-the-reward-is-noisy) where we see a context, here the prompt, before acting.

## The gradient over prompts

The weights $$\theta$$ change the responses, not which prompts are drawn. So the gradient of the average is the average of the gradients:

$$
\grad J(\theta)=\E_{s_0\sim d}\big[\grad J_{s_0}(\theta)\big].
$$

Each $$\grad J_{s_0}$$ is the one-prompt gradient we already have. The [zero-mean property of the score](baselines#lem:zero-mean) holds on each prompt separately, so each prompt may subtract its own baseline $$b(s_0)$$:

$$
\grad J(\theta)=\E_{s_0\sim d}\,\E_{\bm a\sim\pit(\cdot\given s_0)}\big[(R-b(s_0))\,\grad\log\pit(\bm a\given s_0)\big]. \label{eq:contextual-pg}
$$

The baseline may depend on the prompt, but not on the response. One set of weights serves every prompt, so what the model learns on one prompt also shifts its answers to similar prompts.

## One baseline per prompt

A natural choice for $$b(s_0)$$ is the mean reward on that prompt, here its pass rate.

<div class="example" markdown="1">

**Example: one baseline per prompt**

The two prompts again, with pass rates $$0.9$$ and $$0.1$$. The table shows the weight $$R-b$$ of each outcome:

| | global $$b=0.5$$ | per-prompt $$b(s_0)$$ |
|:--|:--:|:--:|
| pass on easy prompt | $$+0.5$$ | $$1-0.9=+0.1$$ |
| fail on easy prompt | $$-0.5$$ | $$-0.9$$ |
| pass on hard prompt | $$+0.5$$ | $$1-0.1=+0.9$$ |
| fail on hard prompt | $$-0.5$$ | $$-0.1$$ |

The expected update is the same either way. The per-prompt version puts its weight on the surprising outcomes: the pass on the hard prompt and the fail on the easy one.

</div>

{% include practice.html notebook="policy_gradient" exercise="8" functions="prompt_weights" %}

## REINFORCE over many prompts

We do not know a prompt's mean reward, so we estimate it from several samples of that same prompt:

1.  Draw a batch of $$B$$ prompts.
2.  For each prompt $$s_0$$, sample $$N$$ responses at temperature $$1$$ and score them. Set $$b(s_0)$$ to their mean reward.
3.  Update the weights with the average over all $$BN$$ responses:

    $$
    \theta\gets\theta+\eta\,\frac1{BN}\sum_{s_0}\sum_{\bm a}\big(R(s_0,\bm a)-b(s_0)\big)\,\grad\log\pit(\bm a\given s_0).
    $$

Here $$b(s_0)$$ includes the reward of the very sample it is subtracted from, although a baseline should not depend on that sample. The harm is small: on average it only shrinks the step by a factor $$1-1/N$$ and leaves its direction unchanged.

## Averaging over prompts

The update above draws the same number of samples for every prompt and averages over all of them, so it climbs $$J$$, the average expected reward. Other ways to average climb other objectives. Take [rejection sampling](rejection-sampling), which on each prompt [follows the gradient of the pass rate](policy-gradient#rejection-sampling-as-reinforce) $$p(s_0)$$. The kept samples can be combined in two ways:

-   **Pool all kept samples** into one SFT set. Each kept sample counts once, so a prompt contributes in proportion to how many of its samples passed. This climbs the total pass rate $$\sum_{s_0}p(s_0)$$.
-   **Average within each prompt**, so each prompt counts once. Dividing a prompt's sum by its number of kept samples, about $$Np(s_0)$$, turns $$\grad p$$ into $$\grad p/p=\grad\log p$$. This climbs $$\sum_{s_0}\log p(s_0)$$, which values a *relative* improvement equally on every prompt.

<div class="example" markdown="1">

**Example: the same samples, averaged two ways**

Two prompts, $$N=8$$ samples each. On the easy prompt ($$p=0.75$$) six pass; on the hard prompt ($$p=0.25$$) two pass.

|                                         | easy prompt | hard prompt |
|:----------------------------------------|:-----------:|:-----------:|
| kept samples                            | 6 | 2 |
| share of the update, pooled             | $$6/8=75\%$$ | $$2/8=25\%$$ |
| share of the update, per-prompt average | $$50\%$$ | $$50\%$$ |

Raising the hard prompt from $$0.25$$ to $$0.26$$ is worth $$0.01$$ under the pooled objective and $$\ln(0.26/0.25)\approx0.039$$ under the per-prompt one; the same $$+0.01$$ on the easy prompt is worth $$0.01$$ and $$\ln(0.76/0.75)\approx0.013$$. Neither is wrong; they encode different priorities.

</div>

**The limits of REINFORCE over many prompts.** Nothing stops it from moving the model as far as the reward pulls it, including toward responses that exploit flaws in the checker. The next chapter discusses a safeguard: a penalty for drifting from the starting model. Further reading: [Li and others (2010)](#ref-li2010) on contextual bandits with features; [Sutton and Barto (2018)](#ref-sutton2018), chapter 2.

## References

Li, Lihong, Wei Chu, John Langford, and Robert E. Schapire. 2010. "A Contextual-Bandit Approach to Personalized News Article Recommendation." In *Proceedings of the 19th International Conference on World Wide Web*.
{: #ref-li2010 .csl-entry}

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}
