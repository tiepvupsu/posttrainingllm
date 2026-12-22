---
layout: "section"
lang: "en"
title: "Reward-to-go"
slug: "reward-to-go"
permalink: "/reward-to-go"
---

[The basic estimator](pg-derive#thm:pg) weights the score of $$a_t$$ by the whole return, including rewards earned *before* $$a_t$$ was taken. An action cannot change the past, so those rewards should not count. This page proves they can be dropped.

## The theorem

The *reward-to-go* collects the rewards from step $$t$$ on ([the return](return#eq:rtg)):

$$
\hat R_t=\sum_{t'=t}^{T-1}\gamma^{t'-t}r_{t'}.
$$

<div class="theorem theorem-theorem" id="thm:rtg" markdown="1">

**Theorem (Reward-to-go policy gradient)**

$$
\grad J(\pit)=\E_{\tau\sim\pit}\Big[\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t)\,\gamma^t\hat R_t\Big]. \label{eq:pg-rtg}
$$

For $$\gamma=1$$ the weight is simply $$\hat R_t$$.

</div>
<div class="derivation" markdown="1">

**Step by step: past rewards drop out**

1. **Split the return at time $$t$$.** $$R(\tau)=\sum_{t'<t}\gamma^{t'}r_{t'}+\gamma^t\hat R_t$$: the past, and the discounted reward-to-go.
2. **The past is fixed before $$a_t$$.** Each $$r_{t'}$$ with $$t'<t$$ depends only on $$(s_{t'},a_{t'},s_{t'+1})$$, all determined before $$a_t$$ is drawn.
3. **Apply the lemma.** By [EGLP at a state](pg-eglp#lem:eglp-state), $$\E[r_{t'}\,\grad\log\pit(a_t\given s_t)]=0$$ for each such $$t'$$.
4. **Drop those terms.** In the $$t$$-th term of [the basic estimator](pg-derive#eq:pg-basic), only $$\gamma^t\hat R_t$$ remains, which gives [](#eq:pg-rtg).

</div>

Why this lowers the noise: the past rewards are random and contribute zero on average, so removing them removes their variance from every term.

<div class="example" markdown="1">

**Example: weights with and without reward-to-go**

An episode of three steps with rewards $$(1,1,1)$$ and $$\gamma=1$$.

-   **Basic estimator.** Every score is weighted by $$R(\tau)=3$$.
-   **Reward-to-go.** The weights are $$(\hat R_0,\hat R_1,\hat R_2)=(3,2,1)$$. The last action is credited only with the reward that came after it.

Now take CartPole, a control task where the reward is $$+1$$ per step the pole stays up (described on [the REINFORCE page](reinforce#cartpole)). In an episode that fails at step $$500$$, the action that let the pole fall gets weight $$500$$ under the basic estimator and $$1$$ under reward-to-go. Both are right on average; the second is far less noisy.

</div>

## In a language model

With a single reward $$R$$ at the end and $$\gamma=1$$, every token's reward-to-go is the same number $$R$$, so reward-to-go changes nothing. The noise must be removed by a [baseline](state-baselines) instead.

Reward-to-go matters once rewards arrive along the response. In RLHF with the [KL in the reward](basic-loop#kl-in-reward), each token pays its own KL cost. With reward-to-go a token is charged only for the KL of itself and the tokens after it, not for drift that happened before it was written.

<div class="pitfall" markdown="1">

**Pitfall: the dropped discount factor**

Nearly every implementation uses $$\hat R_t$$ without the factor $$\gamma^t$$ in front. The result is no longer the gradient of the discounted objective; in general it is not the gradient of any objective ([Nota and Thomas 2020](#ref-nota2020)). It weights late steps as heavily as early ones, which is what we want when $$\gamma$$ is only a device to reduce noise. For language models $$\gamma=1$$, so the issue disappears.

</div>

<div class="keyidea" markdown="1">

**Key idea**

Weight the score of $$a_t$$ by the rewards from $$t$$ on, $$\hat R_t$$, not by the whole return. The past cannot be changed by $$a_t$$ and only adds noise.

</div>

**The vanilla method.** Compute $$\hat R_t=r_t+\gamma\hat R_{t+1}$$ backwards along each trajectory and use it as the weight in the [surrogate loss](pg-implement#eq:pg-loss).

**Its limits.** $$\hat R_t$$ still contains everything that is predictable from the state: in a state where the pole is already falling, the return is low whichever action is taken. The next page removes that part.

## References

Nota, Chris, and Philip S. Thomas. 2020. "Is the Policy Gradient a Gradient?" In *International Conference on Autonomous Agents and Multiagent Systems*.
{: #ref-nota2020 .csl-entry}
