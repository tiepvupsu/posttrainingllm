---
layout: "section"
lang: "en"
title: "GRPO: a baseline from a group of samples"
slug: "grpo"
permalink: "/grpo"
---

[The basic RL loop](basic-loop) with a [verifier](rlvr) as reward uses one baseline for the whole batch. GRPO (Group Relative Policy Optimization, [Shao and others 2024](#ref-shao2024)) samples several responses per prompt and uses their own average as the baseline. This page shows what that changes, what it optimizes, and the two tricks GRPO borrows from PPO.

## What GRPO changes in the loop

| step of the basic loop | what GRPO does instead |
|:--|:--|
| 2. Generate | Sample a *group* of $$G$$ responses for each prompt, often $$G=8$$ or $$16$$. |
| 3. Score | Score each with the verifier: $$R_1,\dots,R_G$$. The KL penalty is not added to the reward; it becomes a separate $$\beta k_3$$ term in the loss, or is dropped. |
| 4. Baseline | Use the group's own mean $$\bar R$$ and standard deviation $$\hat\sigma$$: $$\hat A_i=(R_i-\bar R)/\hat\sigma$$. Every token of response $$i$$ gets the same weight $$\hat A_i$$. |
| 5. Update | Average the token terms within each response, then over the group, and take several steps on the same batch, with a [clip](#reusing-a-batch-the-ratio-and-the-clip) that limits how far they go. |

What GRPO does *not* need: no learned reward model, because the verifier is a program, and no learned baseline, because the baseline comes from the group. Only the policy and the frozen reference are in memory.

<div class="example" markdown="1">

**Example: one group on the discount prompt**

From $$\pit=(0.5,0.3,0.2)$$ we sample $$G=4$$ answers: A, B, A, C, with rewards $$(1,0,1,0)$$. Then $$\bar R=0.5$$, $$\hat\sigma=0.5$$, and the advantages are $$(+1,-1,+1,-1)$$. Both A samples are pushed up; B and C are pushed down. This is step 4 of the basic loop with $$b=0.5$$, scaled by $$1/\hat\sigma=2$$.

</div>

## Why a baseline per prompt

Prompts differ in difficulty, and a shared baseline mixes them up.

<div class="example" markdown="1">

**Example: batch baseline versus group baseline**

A batch has an easy prompt and a hard prompt, with $$4$$ samples each. On the easy prompt three pass: $$(1,1,1,0)$$. On the hard prompt one passes: $$(0,0,0,1)$$.

| | batch mean ($$0.5$$) | group mean |
|:--|:--:|:--:|
| easy prompt, passing | $$+0.5$$ | $$1-0.75=+0.25$$ |
| easy prompt, failing | $$-0.5$$ | $$0-0.75=-0.75$$ |
| hard prompt, failing | $$-0.5$$ | $$0-0.25=-0.25$$ |
| hard prompt, passing | $$+0.5$$ | $$1-0.25=+0.75$$ |

With the group mean, the rare success on the hard prompt gets the largest push up, and the rare failure on the easy prompt the largest push down. Each response is judged against what the model usually does *on that prompt* ([one baseline per prompt](many-prompts#one-baseline-per-prompt)).

</div>

The group baseline has a blind spot: if all $$G$$ samples get the same reward, every advantage is $$0$$ and the prompt teaches nothing. [When GRPO struggles](grpo-limits#groups-that-are-all-right-or-all-wrong) works out how often this happens and what to do about it.

## Three group baselines

For a prompt with $$G$$ sampled responses and rewards $$R_1,\dots,R_G$$, three advantages are in common use:

-   **Mean only:** $$\hat A_i=R_i-\bar R$$.
-   **RLOO, leave-one-out:** $$\hat A_i=R_i-\frac{1}{G-1}\sum_{j\ne i}R_j$$ ([Ahmadian and others 2024](#ref-ahmadian2024)).
-   **GRPO:** $$\hat A_i=(R_i-\bar R)/(\hat\sigma+\epsilon)$$, with a small $$\epsilon$$ to avoid dividing by zero.

<div class="example" markdown="1">

**Example: three advantages for one group**

A group of $$G=4$$ samples comes out A, B, B, C: rewards $$(1,0,0,0)$$. Then $$\bar R=0.25$$ and $$\hat\sigma=\sqrt{0.25\cdot0.75}=0.433$$.

| | passing response | each failing response |
|:--|:--:|:--:|
| mean only | $$+0.75$$ | $$-0.25$$ |
| RLOO | $$1-0=+1$$ | $$0-\frac13=-0.33$$ |
| GRPO | $$+1.73$$ | $$-0.58$$ |

All three push the passing response up and the failing ones down, and in all three the advantages sum to zero. RLOO is exactly $$\frac{G}{G-1}=\frac43$$ times the mean-only version. GRPO rescales by $$1/0.433=2.31$$; a group with rewards $$(1,1,0,0)$$ would have $$\hat\sigma=0.5$$ and a scale of only $$2$$, so rarer outcomes get larger steps.

</div>

{% include practice.html notebook="grpo" exercise="2" functions="group_advantages" %}

<details markdown="1">
<summary>Show code</summary>

```python
R = np.array([1.0, 0.0, 0.0, 0.0]); G = len(R)
loo = (R.sum() - R) / (G - 1)           # leave-one-out mean
print("mean only:", (R - R.mean()).round(2))
print("RLOO:     ", (R - loo).round(2))
print("GRPO:     ", ((R - R.mean()) / R.std()).round(2))
w = lambda p: 1 / np.sqrt(p * (1 - p))  # GRPO's weight
print(f"weight p=0.02 vs p=0.5: {w(0.02) / w(0.5):.1f}x")
```

*Output:*

```
mean only: [ 0.75 -0.25 -0.25 -0.25]
RLOO:      [ 1.   -0.33 -0.33 -0.33]
GRPO:      [ 1.73 -0.58 -0.58 -0.58]
weight p=0.02 vs p=0.5: 3.6x
```

</details>

The three differ in what they optimize.

<div class="theorem theorem-proposition" id="prop:group" markdown="1">

**Proposition (What RLOO and GRPO estimate)**

Let $$\bm a_1,\dots,\bm a_G$$ be independent samples from $$\pit(\cdot\given s_0)$$, $$\psi_i=\grad\log\pit(\bm a_i\given s_0)$$, and $$g(s_0)=\E[R_1\psi_1]$$ the true gradient for the prompt.

1.  RLOO is unbiased: $$\E[\hat A^{\text{RLOO}}_i\psi_i]=g(s_0)$$.
2.  Mean-only is RLOO scaled down: $$\E[(R_i-\bar R)\psi_i]=\big(1-\tfrac1G\big)g(s_0)$$.
3.  For pass/fail rewards with pass rate $$p(s_0)$$ and large $$G$$, the GRPO update climbs $$\sum_{s_0}2\arcsin\sqrt{p(s_0)}$$, not the total pass rate $$\sum_{s_0}p(s_0)$$.

</div>
<div class="derivation" markdown="1">

**Step by step: what the group baselines estimate**

1. **RLOO.** The leave-one-out mean $$b_i$$ uses only the other samples, which are independent of $$\bm a_i$$. So $$\E[b_i\psi_i]=\E[b_i]\,\E[\psi_i]=0$$, since the score [averages to zero](pg-baselines#lem:zero-mean). Hence $$\E[(R_i-b_i)\psi_i]=\E[R_i\psi_i]=g$$.
2. **Mean only.** $$R_i-\bar R=\frac{G-1}{G}R_i-\frac1G\sum_{j\ne i}R_j=\frac{G-1}{G}\big(R_i-b_i\big)$$. Take expectations and use step 1.
3. **GRPO.** For large $$G$$, $$\bar R\to p$$ and $$\hat\sigma\to\sqrt{p(1-p)}$$, the standard deviation of a pass/fail reward. So the update for one prompt tends to $$g/\sqrt{p(1-p)}=\grad p/\sqrt{p(1-p)}$$, using $$g=\grad p$$ ([filtered SFT](rs-policy-gradient#prop:filtered-sft)).
4. **Recognize a derivative.** $$\frac{d}{dp}\,2\arcsin\sqrt p=\frac{1}{\sqrt{p(1-p)}}$$, so $$\grad p/\sqrt{p(1-p)}=\grad\,2\arcsin\sqrt{p}$$ by the chain rule.

</div>

Part 3 says that dividing by $$\hat\sigma$$ changes the objective. A prompt at $$p=0.02$$ gets $$3.6$$ times the weight of a prompt at $$p=0.5$$. That can help: it keeps signal flowing from hard prompts. It can also hurt: it amplifies prompts whose reward is nearly constant, where the advantage is mostly noise. [The next page](grpo-limits#dividing-by-the-standard-deviation) returns to this.

## Reusing a batch: the ratio and the clip

Generating responses is the expensive part, so GRPO takes several gradient steps on each batch, two ideas it borrows from PPO.

-   **The ratio.** After the first step, the samples no longer come from the current policy $$\pit$$ but from the snapshot that generated them, $$\pi_{\theta_{\text{old}}}$$. Each sample's term is multiplied by the [importance weight](many-prompts#evaluating-one-policy-with-anothers-samples) $$\rho=\pit(a\given s)/\pi_{\theta_{\text{old}}}(a\given s)$$, which starts at $$1$$.
-   **The clip.** To stop one batch from moving the policy too far, the ratio is clipped to $$[1-\epsilon,1+\epsilon]$$, usually with $$\epsilon=0.2$$. Once a sample has moved its own probability by $$20\%$$ in the direction its advantage asks, it stops contributing a gradient.

<div class="example" markdown="1">

**Example: where the clip stops each answer**

For the group A, B, B, C on the discount prompt, with old probabilities $$(0.5,0.3,0.2)$$ and rewards $$(1,0,0,0)$$:

| answer | old prob. | advantage | pushed | stops pushing at |
|:--|:--:|:--:|:--:|:--:|
| A | $$0.5$$ | $$+1.73$$ | up | $$1.2\times0.5=0.60$$ |
| B | $$0.3$$ | $$-0.58$$ | down | $$0.8\times0.3=0.24$$ |
| C | $$0.2$$ | $$-0.58$$ | down | $$0.8\times0.2=0.16$$ |

However many steps are taken on this batch, A's own sample cannot lift $$\pi(A)$$ above about $$0.6$$. The next batch, sampled from the new policy, starts the same limits again from there.

</div>

Part II derives why a limit on the step is needed (a bad step changes the data that comes next) and what the clip does not guarantee.

{% include practice.html notebook="grpo" exercise="3" functions="grpo_loss" %}

<div class="keyidea" markdown="1">

**Key idea**

GRPO is the basic loop with a group of samples per prompt and the group's mean (divided by its standard deviation) as the baseline. It needs no critic and no reward model, but learns nothing from groups where every sample gets the same reward.

</div>

**The vanilla method.** Per prompt: sample $$G$$ responses, score them, set $$\hat A_i=(R_i-\bar R)/\hat\sigma$$, and take a few clipped policy-gradient steps on the batch, with an optional $$\beta k_3$$ penalty in the loss.

**Its limits.** All-same groups waste their samples; the division by $$\hat\sigma$$ changes the objective; and every token of a response gets the same credit. The next page looks at the first two, along with two problems that appear in long runs, and at how Dr. GRPO and DAPO fix them.

## References

Ahmadian, Arash, and others. 2024. "Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs." In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*.
{: #ref-ahmadian2024 .csl-entry}

Shao, Zhihong, and others. 2024. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." *arXiv Preprint arXiv:2402.03300*.
{: #ref-shao2024 .csl-entry}
