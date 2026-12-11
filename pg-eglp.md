---
layout: "section"
lang: "en"
title: "The score has mean zero at every state"
slug: "pg-eglp"
permalink: "/pg-eglp"
---

[The basic estimator](pg-derive#thm:pg) weights every action by the whole return. Every way to choose a better weight rests on one fact: at every state, the score of the policy averages to zero.

## The lemma

The *score* of an action is $$\grad\log\pit(a\given s)$$. For a single distribution, the [expected grad-log-prob lemma](pg-baselines#lem:zero-mean) says the score has mean zero. Applied to the policy at one state, and combined with conditioning, it says more.

<div class="theorem theorem-lemma" id="lem:eglp-state" markdown="1">

**Lemma (EGLP at a state)**

For every state $$s$$, $$\E_{a\sim\pit(\cdot\given s)}[\grad\log\pit(a\given s)]=0$$. Consequently, if $$h_t$$ is anything determined before $$a_t$$ is drawn (the history $$s_0,a_0,\dots,s_t$$, or any function of it), then

$$
\E\big[f(h_t)\,\grad\log\pit(a_t\given s_t)\big]=0 \label{eq:eglp}
$$

for every bounded function $$f$$.

</div>
<div class="derivation" markdown="1">

**Step by step: weights fixed before the action average out**

1. **Mean zero at one state.** $$\sum_a\pit(a\given s)\grad\log\pit(a\given s)=\sum_a\grad\pit(a\given s)=\grad\sum_a\pit(a\given s)=\grad1=0$$.
2. **Condition on the history.** Average first over $$a_t$$ with $$h_t$$ held fixed, then over $$h_t$$ (the tower property): $$\E[f(h_t)\grad\log\pit(a_t\given s_t)]=\E\big[f(h_t)\,\E_{a_t}[\grad\log\pit(a_t\given s_t)\given h_t]\big]$$.
3. **The inner average is zero.** Given $$h_t$$, the state $$s_t$$ is fixed and $$a_t\sim\pit(\cdot\given s_t)$$, so by step 1 the inner average is $$0$$. Hence the whole expression is $$0$$.

</div>

In words: any weight that is fixed *before* the action is drawn adds zero to the expected gradient. It can still add noise. Two such weights are worth removing: rewards that came before the action ([reward-to-go](reward-to-go)), and the value of the current state ([baselines](state-baselines)).

The condition matters. A weight that depends on $$a_t$$ or on anything after it is not covered, and subtracting it biases the gradient. This is the most common way to break a policy gradient by accident.

## At one state of the discount prompt

<div class="example" markdown="1">

**Example: the lemma after "divide"**

Use the two-decision discount prompt ([running example](values#credit-per-token)). At the state after "divide", the policy is $$(\frac56,\frac16)$$ over ("$25", "$24"), a softmax of two logits.

**Scores.** For a softmax the score is $$e_a-\pit$$: $$(\frac16,-\frac16)$$ for "$25" and $$(-\frac56,\frac56)$$ for "$24".

**Their average.** $$\frac56(\frac16,-\frac16)+\frac16(-\frac56,\frac56)=(0,0)$$.

**With the reward as weight.** "$24" has $$R=0$$, so the expected update is $$\frac56\cdot1\cdot(\frac16,-\frac16)=(0.139,-0.139)$$.

**Subtract the value of the state, $$0.833$$.** "$25" now contributes $$\frac56\cdot(1-0.833)\cdot(\frac16,-\frac16)=(0.023,-0.023)$$ and "$24" contributes $$\frac16\cdot(0-0.833)\cdot(-\frac56,\frac56)=(0.116,-0.116)$$. The sum is again $$(0.139,-0.139)$$.

Same expected update, but split differently between the two samples: the wrong answer "$24" is now pushed down directly instead of being ignored.

</div>

<div class="keyidea" markdown="1">

**Key idea**

$$\E[f(h_t)\,\grad\log\pit(a_t\given s_t)]=0$$ for any $$f$$ of what happened before $$a_t$$. So anything fixed before the action can be added to or removed from its weight without changing the expected gradient.

</div>

**Its limits.** The lemma says which weights are allowed, not which is best. The next two pages use it twice: once to drop past rewards, and once to subtract a baseline.
