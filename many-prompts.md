---
layout: "section"
lang: "en"
title: "Many prompts: contextual bandits"
slug: "many-prompts"
permalink: "/many-prompts"
---

So far the setting had [one prompt](policy-gradient#the-goal). A training set has many, and both the best answer and the right [baseline](pg-baselines) depend on the prompt. This page adds the prompt to the setting, and shows how data sampled from one policy can evaluate another.

## The contextual bandit

In most real problems we observe something before acting: the query, the user, the prompt. A *contextual bandit* adds this. In each round:

1.  a state $$s$$ (also called a *context*) is drawn from a distribution $$d(s)$$;
2.  the learner chooses $$a\sim\pi(\cdot\given s)$$;
3.  it observes a reward $$r$$ with mean $$\mu(s,a)$$.

The next state is drawn afresh from $$d$$: the action has no effect on it. That last property is what separates a contextual bandit from the full RL problem of Part II, where actions change the next state.

For a language model, the state is the prompt $$s_0$$, the action is the whole response $$\bm a$$, and the reward is $$R(s_0,\bm a)$$. It is a contextual bandit with an enormous action set, made workable because the score of a response is a sum of per-token scores.

The objective and its gradient follow from the [log-derivative trick](policy-gradient#lem:score) applied to the pair $$(s,a)$$, in which only $$\pit(a\given s)$$ depends on $$\theta$$:

$$
J(\theta)=\E_{s\sim d}\,\E_{a\sim\pit(\cdot\given s)}[r],\qquad
\grad J=\E_{s\sim d}\,\E_{a\sim\pit(\cdot\given s)}\big[(r-b(s))\,\grad\log\pit(a\given s)\big]. \label{eq:contextual-pg}
$$

The [zero-mean property of the score](pg-baselines#lem:zero-mean) holds for each $$s$$ separately, so the baseline may now depend on the state, but not on the action.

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

The expected update is the same either way. The per-prompt version puts its weight on the surprising outcomes: a pass on the hard prompt is a real discovery, a pass on the easy one is expected. Estimating each prompt's pass rate from several samples of that same prompt is exactly what group-based methods such as [GRPO](grpo) do.

</div>

A small experiment shows the size of the effect. Three kinds of context (frequencies $$0.5,0.3,0.2$$) and four actions, with mean rewards

$$
\mu(s,a)=\begin{pmatrix}1.0&0.6&0.3&0.2\\0.3&0.9&0.5&0.3\\0.2&0.3&0.4&0.8\end{pmatrix}
\quad(\text{rows: contexts }s,\text{ columns: actions }a).
$$

The best single action earns $$0.63$$ per round; the best action *per context* earns $$0.93$$. A policy that ignores the context converges to a single action and loses $$0.30$$ per round forever. A contextual policy (one logit vector per context, one mean baseline per context) drives the loss per round to $$0.005$$ ([the figure below](#fig:contextual)).

<figure id="fig:contextual" markdown="1">

![Figure]({{ '/assets/figures/contextual-bandit.png' | relative_url }})

<figcaption markdown="span">Cumulative regret, averaged over 100 runs, for a context-blind and a contextual softmax policy-gradient learner on the three-context, four-action problem.</figcaption>
</figure>

## Evaluating one policy with another's samples

Sometimes the samples come from a different policy than the one we care about: logged data from a deployed system, or responses sampled by the model a few updates ago. Write $$\pi_b$$ for the *behavior policy* that produced the samples and $$\pi$$ for the policy we want to evaluate. *Inverse propensity scoring* (IPS) reweights each logged reward by how much more or less likely $$\pi$$ was to take the logged action:

$$
\hat J_{\text{IPS}}(\pi)=\frac1n\sum_{i=1}^n\frac{\pi(a_i\given s_i)}{\pi_b(a_i\given s_i)}\,r_i. \label{eq:ips}
$$

The ratio $$\pi/\pi_b$$ is called the *importance weight*.

<div class="derivation" markdown="1">

**Step by step: why the importance weight works**

1. **Write the average under $$\pi_b$$ as a sum.** For one state, $$\E_{a\sim\pi_b}\big[\tfrac{\pi(a\given s)}{\pi_b(a\given s)}\,r\big]=\sum_a\pi_b(a\given s)\,\tfrac{\pi(a\given s)}{\pi_b(a\given s)}\,\mu(s,a)$$.
2. **Cancel $$\pi_b$$.** This leaves $$\sum_a\pi(a\given s)\,\mu(s,a)$$, the expected reward under $$\pi$$.
3. **The condition.** The cancellation needs $$\pi_b(a\given s)>0$$ wherever $$\pi(a\given s)>0$$: no logged data can tell us about an action the behavior policy never takes.

</div>

So IPS is unbiased. Its variance grows with $$\E_{\pi_b}[(\pi/\pi_b)^2]$$, which is why practitioners clip the weights or divide by their sum.

<div class="example" markdown="1">

**Example: evaluating a new policy from logs**

A behavior policy chose action 1 with probability $$0.8$$ and action 2 with $$0.2$$. We want the value of a new policy that would choose them with probabilities $$0.2$$ and $$0.8$$. A logged action-1 reward gets weight $$0.2/0.8=0.25$$; a logged action-2 reward gets weight $$0.8/0.2=4$$. If the true success rates are $$0.3$$ and $$0.5$$, the IPS estimate averages to $$0.8\cdot0.25\cdot0.3+0.2\cdot4\cdot0.5=0.06+0.40=0.46$$, which is the new policy's true value $$0.2\cdot0.3+0.8\cdot0.5$$. The weight of $$4$$ on scarce data is also where the variance comes from: a few lucky action-2 successes move the estimate a lot.

</div>

<div class="llmlink" markdown="1">

**LLM link**

Reusing a batch of responses after the model has taken a gradient step is the same problem: the samples came from the model of a moment ago, $$\pi_{\theta_{\text{old}}}$$, and each must be reweighted by $$\pit(a\given s)/\pi_{\theta_{\text{old}}}(a\given s)$$. GRPO and PPO do exactly this, and clip the weight. Asynchronous training systems, whose samples come from a model a few steps old, need the same correction.

</div>

{% include practice.html notebook="policy_gradient" exercise="10" functions="ips_estimate" %}

<div class="keyidea" markdown="1">

**Key idea**

With many prompts, the policy gradient is averaged over prompts, and the baseline should be per prompt. Samples from one policy can evaluate another through the importance weight $$\pi/\pi_b$$, unbiased but noisy when the two policies differ.

</div>

**The vanilla method.** For each prompt, sample several responses, use their mean reward as that prompt's baseline, and step along $$\sum(R-b(s_0))\,\grad\log\pit(\bm a\given s_0)$$.

**Its limits.** Nothing stops this from moving the model as far as the reward pulls it, including toward responses that exploit flaws in the checker. The next chapter adds a safeguard: a penalty for drifting from the starting model. Further reading: [Li and others (2010)](#ref-li2010) on contextual bandits with features; [Sutton and Barto (2018)](#ref-sutton2018), chapter 2.

## References

Li, Lihong, Wei Chu, John Langford, and Robert E. Schapire. 2010. "A Contextual-Bandit Approach to Personalized News Article Recommendation." In *Proceedings of the 19th International Conference on World Wide Web*.
{: #ref-li2010 .csl-entry}

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}
