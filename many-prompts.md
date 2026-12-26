---
layout: "section"
lang: "en"
title: "Many prompts: contextual bandits"
slug: "many-prompts"
permalink: "/many-prompts"
---

So far the setting had [one prompt](policy-gradient#the-goal). A training set has many, and both the best answer and the right [baseline](baselines) depend on the prompt. This page adds the prompt to the setting.

## The contextual bandit

In most real problems we observe something before acting: the query, the user, the prompt. A *contextual bandit* adds this. In each round:

1.  a state $$s$$ (also called a *context*) is drawn from a distribution $$d(s)$$;
2.  the learner chooses $$a\sim\pi(\cdot\given s)$$;
3.  it observes a reward $$r$$ with mean $$\mu(s,a)$$.

The next state is drawn afresh from $$d$$: the action has no effect on it. That last property is what separates a contextual bandit from the full RL problem of Part II, where actions change the next state.

For a language model, the state is the prompt $$s_0$$, the action is the whole response $$\bm a$$, and the reward is $$R(s_0,\bm a)$$. It is a contextual bandit with an enormous action set. Per-answer statistics are useless there ([exploration](exploration#why-the-policy-gradient-carries-over)), but the policy gradient keeps none: it learns through weights shared across all prompts and responses.

The objective and its gradient follow from the [log-derivative trick](policy-gradient#lem:score) applied to the pair $$(s,a)$$, in which only $$\pit(a\given s)$$ depends on $$\theta$$:

$$
J(\theta)=\E_{s\sim d}\,\E_{a\sim\pit(\cdot\given s)}[r],\qquad
\grad J=\E_{s\sim d}\,\E_{a\sim\pit(\cdot\given s)}\big[(r-b(s))\,\grad\log\pit(a\given s)\big]. \label{eq:contextual-pg}
$$

The [zero-mean property of the score](baselines#lem:zero-mean) holds for each $$s$$ separately, so the baseline may now depend on the state, but not on the action.

## One baseline per prompt

A per-state baseline matters when states differ in their typical reward. A global mean leaves the differences between states inside the weight $$r-b$$, where they are pure noise.

<div class="example" markdown="1">

**Example: one baseline per prompt**

Two prompts with a pass/fail checker. On the easy prompt the model passes $$90\%$$ of the time, on the hard one $$10\%$$.

| | global $$b=0.5$$ | per-prompt $$b$$ |
|:--|:--:|:--:|
| pass on easy prompt | $$+0.5$$ | $$1-0.9=+0.1$$ |
| fail on easy prompt | $$-0.5$$ | $$-0.9$$ |
| pass on hard prompt | $$+0.5$$ | $$1-0.1=+0.9$$ |
| fail on hard prompt | $$-0.5$$ | $$-0.1$$ |

The expected update is the same either way. The per-prompt version puts its weight on the surprising outcomes: a pass on the hard prompt is a real discovery, a pass on the easy one is expected. Estimating each prompt's pass rate from several samples of that same prompt is exactly what group-based methods such as GRPO do.

</div>

## Averaging over prompts

The samples from all prompts are combined into one update, and how they are averaged decides which total objective the update climbs. Take [rejection sampling](rejection-sampling), which on each prompt [follows the gradient of the pass rate](policy-gradient#rejection-sampling-as-reinforce) $$p(s_0)$$:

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



**The vanilla method.** For each prompt, sample several responses, use their mean reward as that prompt's baseline, and step along $$\sum(R-b(s_0))\,\grad\log\pit(\bm a\given s_0)$$.

**Its limits.** Nothing stops this from moving the model as far as the reward pulls it, including toward responses that exploit flaws in the checker. The next chapter adds a safeguard: a penalty for drifting from the starting model. Further reading: [Li and others (2010)](#ref-li2010) on contextual bandits with features; [Sutton and Barto (2018)](#ref-sutton2018), chapter 2.

## References

Li, Lihong, Wei Chu, John Langford, and Robert E. Schapire. 2010. "A Contextual-Bandit Approach to Personalized News Article Recommendation." In *Proceedings of the 19th International Conference on World Wide Web*.
{: #ref-li2010 .csl-entry}

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}
