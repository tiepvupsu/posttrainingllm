---
layout: "section"
lang: "en"
title: "Why step size is the real problem"
slug: "step-size"
permalink: "/step-size"
---

[Policy gradients](pg-many-steps) and [GAE](gae) say which way to move the policy. This page asks how far, and shows why the answer matters more in RL than in supervised learning.

## A step too far

In supervised learning, a step that is too large is a nuisance: the loss goes up, and the next batch, drawn from the same fixed dataset, pulls the parameters back. In RL the data is drawn *by the policy*. A bad step changes which data arrives next, and the data that would undo it may stop arriving.

<div class="example" markdown="1">

**Example: one noisy sample, two step sizes**

The policy is a softmax over three logits, $$\pit=(0.5,0.3,0.2)$$ for the answers A (correct), B and C. Suppose one sample is B and, through noise in the reward (a lenient checker, a reward model's error), it gets advantage $$+1$$. The gradient of $$\log\pit(B)$$ with respect to the logits is $$e_B-\pit=(-0.5,+0.7,-0.2)$$ ([softmax score](policy-gradient#eq:softmax-score)), and the update adds $$\eta$$ times that to the logits.

|                                | $$\pi(A)$$ | $$\pi(B)$$ | $$\pi(C)$$ |
|:-------------------------------|:----------:|:----------:|:----------:|
| before                         |  $$0.50$$  |  $$0.30$$  |  $$0.20$$  |
| after a step with $$\eta=0.5$$ |  $$0.39$$  |  $$0.43$$  |  $$0.18$$  |
| after a step with $$\eta=5$$   | $$0.004$$  | $$0.989$$  | $$0.007$$  |

-   **The small step is a mistake the next batch can correct.** A is still sampled $$39\%$$ of the time, and with positive advantage it is pushed back up.
-   **The large step is not.** The policy now writes B $$99\%$$ of the time. A appears in about one sample in $$250$$, so the evidence that would correct the step has almost disappeared. And since nearly every sample is B, the [group baselines](grpo) make most advantages zero as well.

</div>

The size of a step in parameters says little about the size of the change in the policy: the same $$\eta$$ can move a probability by $$0.1$$ or by $$0.7$$, depending on where the policy is. What we want to control is the change in the *policy*.

## An exact formula for the improvement

How much better is a new policy $$\pi'$$ than the current $$\pi$$? There is an exact answer in terms of the old policy's [advantage](values) $$A^\pi$$ ([Kakade and Langford 2002](#ref-kakade2002)).

<div class="theorem theorem-lemma" id="lem:pdl" markdown="1">

**Lemma (Performance difference)**

For any two policies $$\pi$$ and $$\pi'$$ with the same start distribution,

$$
J(\pi')-J(\pi)=\E_{\tau\sim\pi'}\Big[\sum_t\gamma^tA^\pi(s_t,a_t)\Big]. \label{eq:pdl}
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the performance difference lemma**

1. **Advantage as a one-step quantity.** Since $$Q^\pi(s,a)=\E[r+\gamma V^\pi(s')\given s,a]$$ ([Bellman](bellman#prop:bellman)), $$A^\pi(s_t,a_t)=\E\big[r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\given s_t,a_t\big]$$. This holds whichever policy chose $$a_t$$: $$A^\pi$$ is a fixed function of $$(s,a)$$.
2. **Sum along a trajectory of the new policy.** Take $$\tau\sim\pi'$$ and sum $$\gamma^t$$ times the bracket. The $$V^\pi$$ terms telescope: $$\sum_t\gamma^t\big(r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\big)=\sum_t\gamma^tr_t-V^\pi(s_0)$$.
3. **Take expectations under $$\pi'$$.** The left side becomes $$\E_{\tau\sim\pi'}[\sum_t\gamma^tA^\pi(s_t,a_t)]$$ by step 1. On the right, $$\E_{\tau\sim\pi'}[\sum_t\gamma^tr_t]=J(\pi')$$, and $$s_0$$ has the same distribution under both policies, so $$\E[V^\pi(s_0)]=J(\pi)$$.

</div>

In words: the new policy is better by the old policy's advantage of the actions it takes, in the states it visits.

-   **The actions are easy.** For each state, an average over $$a\sim\pi'$$ can be computed from samples $$a\sim\pi$$ with the [importance ratio](many-prompts#evaluating-one-policy-with-anothers-samples): $$\E_{a\sim\pi'}[A^\pi(s,a)]=\E_{a\sim\pi}\big[\frac{\pi'(a\given s)}{\pi(a\given s)}A^\pi(s,a)\big]$$.
-   **The states are the problem.** [](#eq:pdl) needs the states that $$\pi'$$ would visit, and we only have states from $$\pi$$.

## The surrogate objective

Replace the new policy's states by the old policy's, and define the *surrogate*

$$
L_\pi(\pi')=\E_{\tau\sim\pi}\Big[\sum_t\gamma^t\,\rho_t\,A^\pi(s_t,a_t)\Big],\qquad
\rho_t=\frac{\pi'(a_t\given s_t)}{\pi(a_t\given s_t)} . \label{eq:surrogate}
$$

Everything in it can be estimated from the batch we already have. Two facts make it the right object.

**It agrees with the truth to first order.**

-   At $$\pi'=\pi$$, every $$\rho_t=1$$ and $$L_\pi(\pi)=0=J(\pi)-J(\pi)$$.
-   Its gradient there is the policy gradient. With $$\pi'=\pit$$, $$\grad\rho_t=\rho_t\grad\log\pit(a_t\given s_t)$$, which at $$\rho_t=1$$ is $$\grad\log\pit(a_t\given s_t)$$. So $$\grad L=\E[\sum_t\gamma^t\grad\log\pit(a_t\given s_t)A^\pi(s_t,a_t)]$$, the [advantage form](advantage-forms#prop:q-form).

So one small step along $$\grad L$$ is exactly what the previous chapters did.

**It is trustworthy only nearby.** The error from using the wrong states grows with how different $$\pi'$$ is from $$\pi$$. [Schulman and others 2015](#ref-schulman2015trpo), building on [Kakade and Langford 2002](#ref-kakade2002), bound it by the largest KL divergence between the two policies over states:

$$
J(\pi')-J(\pi)\ \ge\ L_\pi(\pi')-C\max_s\KL\big(\pi(\cdot\given s)\,\Vert\,\pi'(\cdot\given s)\big),
$$

with $$C=4\gamma\max_{s,a}\vert A^\pi(s,a)\vert/(1-\gamma)^2$$. Maximizing the right-hand side guarantees improvement, but $$C$$ is huge and the resulting steps tiny. The practical reading is the useful part: *maximize the surrogate, but stay within a small KL of the policy that collected the data*. That region is the *trust region*.

<div class="keyidea" markdown="1">

**Key idea**

The surrogate $$\E[\rho_tA_t]$$ is the policy-gradient objective written so it can be evaluated for a policy other than the one that sampled. It is accurate only near that policy, so every method in this chapter limits how far the new policy moves: by a KL constraint (TRPO), a KL penalty, or a clip on $$\rho_t$$ (PPO).

</div>

<div class="llmlink" markdown="1">

**LLM link: the sequence-level case**

For a whole response with one reward at the end, the only state is the prompt $$s_0$$, whose distribution does not depend on the policy. The surrogate is then exact: $$J(\pi')=\E_{s_0}\E_{\bm a\sim\pi}\big[\frac{\pi'(\bm a\given s_0)}{\pi(\bm a\given s_0)}R\big]$$, the [IPS estimator](many-prompts#eq:ips). What stops large steps there is not bias but variance: the sequence ratio is a product of one ratio per token, and a product of a thousand numbers near $$1$$ can be enormous. This is why PPO and GRPO for language models use [per-token ratios](ppo-llm#one-iteration-of-ppo-rlhf).

</div>

**Its limits.** The trust region is stated in KL, but a gradient step is taken in parameters, where the same length can mean a tiny or a huge change in KL. The next page measures the step in KL directly.

## References

Kakade, Sham, and John Langford. 2002. "Approximately Optimal Approximate Reinforcement Learning." In *International Conference on Machine Learning*.
{: #ref-kakade2002 .csl-entry}

Schulman, John, Sergey Levine, Pieter Abbeel, Michael Jordan, and Philipp Moritz. 2015. "Trust Region Policy Optimization." In *International Conference on Machine Learning*.
{: #ref-schulman2015trpo .csl-entry}
