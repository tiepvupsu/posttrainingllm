---
layout: "section"
lang: "en"
title: "When GRPO struggles"
slug: "grpo-limits"
permalink: "/grpo-limits"
---

[GRPO](grpo) gets its baseline for free from a group of samples. The same choices that make it simple cause four problems in long runs. This page takes them one at a time, each with its usual fix. Most of the fixes come from two papers: DAPO ([Yu and others 2025](#ref-yu2025dapo)) and Dr. GRPO ([Liu and others 2025](#ref-liu2025drgrpo)).

## Groups that are all right or all wrong

If all $$G$$ samples of a prompt get the same reward, then $$R_i=\bar R$$ for every $$i$$, every advantage is zero, and the prompt teaches nothing. How often does this happen? If the model passes the prompt with probability $$p$$, all $$G$$ samples pass with probability $$p^G$$ and all fail with probability $$(1-p)^G$$, so

$$
P(\text{all the same})=p^G+(1-p)^G. \label{eq:all-same}
$$

<div class="example" markdown="1">

**Example: how many groups are wasted**

| pass rate $$p$$ | $$G=8$$ | $$G=16$$ |
|:--|:--:|:--:|
| $$0.02$$ (very hard) | $$85\%$$ | $$72\%$$ |
| $$0.1$$ | $$43\%$$ | $$19\%$$ |
| $$0.5$$ | $$1\%$$ | $$0\%$$ |
| $$0.9$$ (easy) | $$43\%$$ | $$19\%$$ |

For the first entry, $$0.02^8\approx0$$ and $$0.98^8\approx0.85$$. The waste is at both ends, so it also grows during training, as prompts that were useful become easy.

</div>

**The fix: keep sampling until the batch is full of mixed groups.** DAPO calls this *dynamic sampling*. Groups that are all right or all wrong are dropped, and new prompts are drawn until the batch holds only mixed groups. At $$p=0.02$$ and $$G=8$$, a fraction $$0.15$$ of the groups is mixed, so one useful group costs about $$1/0.15\approx6.7$$ groups of generation.

Dropping groups sounds as if it would bias the update. On average it does not change the direction. The dropped groups contributed exactly zero, so removing them and drawing fresh prompts only fills the batch with more signal, which makes the average step larger.

**What it does not fix.** A prompt the model never solves still gives no mixed group, however long we sample. That needs an easier starting point: easier prompts first, or [SFT](sft) and [rejection sampling](rejection-sampling) to raise the pass rate above zero.

## Dividing by the standard deviation

[We saw](grpo#prop:group) that dividing by $$\hat\sigma$$ changes the objective: prompts that are almost always failed, or almost always solved, get extra weight. One group shows it.

<div class="example" markdown="1">

**Example: one lucky pass versus an even split**

Two groups of $$G=8$$, one with $$4$$ passes and one with a single pass:

| | mean only: pass / fail | GRPO: pass / fail |
|:--|:--:|:--:|
| $$4$$ of $$8$$ pass, $$\hat\sigma=0.5$$ | $$+0.50\ /\ -0.50$$ | $$+1.00\ /\ -1.00$$ |
| $$1$$ of $$8$$ passes, $$\hat\sigma=0.33$$ | $$+0.88\ /\ -0.12$$ | $$+2.65\ /\ -0.38$$ |

The single pass already gets the larger weight without the division, $$0.88$$ against $$0.50$$. Dividing by $$\hat\sigma$$ widens the gap to $$2.65$$ against $$1.00$$. If that pass was a verifier mistake, the mistake gets the largest push of all.

</div>

**The fix: do not divide.** Dr. GRPO uses $$\hat A_i=R_i-\bar R$$, the mean-only baseline. Its average direction is the true gradient of the pass rate.

## Dividing by the length

The last step of GRPO averages the token terms *within each response* before averaging over the group. So the weight on one token of response $$i$$ is $$\hat A_i/\vert\bm a_i\vert$$, where $$\vert\bm a_i\vert$$ is the length of the response in tokens. The policy gradient has no such division: it uses the *sum* $$\log\pit(\bm a_i\given s_0)=\sum_t\log\pit(a_{i,t}\given s_{i,t})$$.

<div class="example" markdown="1">

**Example: a long wrong answer is cheap**

Two wrong answers in the same group both have $$\hat A=-0.58$$. One is $$100$$ tokens long, the other $$1{,}000$$.

| | weight per token |
|:--|:--:|
| short wrong answer | $$-0.58/100=-0.0058$$ |
| long wrong answer | $$-0.58/1000=-0.00058$$ |

Each token of the long answer is pushed down ten times less. For correct answers it is the reverse: each token of a short one is pushed *up* more. So the model is told to be brief when it is right and to ramble when it is wrong.

</div>

In the experiments of [Liu and others (2025)](#ref-liu2025drgrpo), responses kept growing under GRPO even after the reward had slowed down, and wrong answers were substantially shorter once the division was removed.

**The fix: give every token the same weight.** Dr. GRPO divides by a constant instead of the length. DAPO averages over all tokens of the batch at once. In both, two tokens with the same advantage get the same push, whichever response they are in.

## A clip that holds back rare tokens

The clip limits how far one batch can move a token's probability: with $$\epsilon=0.2$$, up to $$1.2$$ times its old value ([the ratio and the clip](grpo#reusing-a-batch-the-ratio-and-the-clip)). A limit on the *ratio* treats likely and unlikely tokens very differently.

<div class="example" markdown="1">

**Example: the same clip on a rare and a common token**

| old probability | upper limit, $$\epsilon=0.2$$ | room to grow |
|:--|:--:|:--:|
| $$0.01$$ | $$0.012$$ | $$0.002$$ |
| $$0.9$$ | $$1.08$$, so no limit at all | $$0.1$$ |

</div>

A rare token that led to a correct answer can barely grow, while a token the model already prefers can go all the way to $$1$$. Over many batches the policy settles on what it already does, its entropy falls, and [exploration](exploration) stops.

**The fix: a higher limit upward.** DAPO clips the ratio to $$[1-\epsilon_{\text{low}},\,1+\epsilon_{\text{high}}]$$ with $$\epsilon_{\text{low}}=0.2$$ and $$\epsilon_{\text{high}}=0.28$$, and calls it *clip-higher*. The lower limit stays, because loosening it would let one batch push rare tokens down toward zero.

## Which variant changes what

| problem | Dr. GRPO | DAPO |
|:--|:--|:--|
| all-same groups | – | keeps only mixed groups |
| division by $$\hat\sigma$$ | removed | kept |
| division by length | replaced by a constant | average over all tokens of the batch |
| rare tokens held back | – | $$\epsilon_{\text{high}}=0.28$$ |
| [responses cut at the length limit](training-samples#responses-that-hit-the-length-limit) | – | masked, or a penalty that grows near the limit |

DAPO also drops the KL penalty, arguing that a model learning long reasoning has to move far from where it started.

How much does each fix buy? DAPO reports the accuracy on the AIME 2024 math competition as its changes are added one after another, starting from a $$32$$-billion-parameter base model:

| training setup | accuracy |
|:--|:--:|
| plain GRPO | $$30\%$$ |
| + mask truncated responses | $$36\%$$ |
| + clip-higher | $$38\%$$ |
| + length penalty near the limit | $$41\%$$ |
| + average over all tokens | $$42\%$$ |
| + only mixed groups | $$50\%$$ |

The last step is the largest, but each gain depends on the changes already made, and this is one model on a test of only $$30$$ problems. Read the table as evidence that the details matter together, not as a ranking of the fixes.

*In code:*

```python
same = lambda p, G: p**G + (1 - p)**G    # P(all pass or all fail)
for p in [0.02, 0.1, 0.5, 0.9]:
    q8, q16 = same(p, 8), same(p, 16)
    print(f"p={p:.2f}  G=8: {q8:.0%}  G=16: {q16:.0%}  "
          f"groups per mixed group (G=8): {1/(1-q8):.1f}")
for k in [4, 1]:                         # passes out of 8
    R = np.array([1.0]*k + [0.0]*(8-k))
    A = R - R.mean()
    print(f"{k} of 8 pass: mean only {A[0]:+.2f}/{A[-1]:+.2f}"
          f"  GRPO {A[0]/R.std():+.2f}/{A[-1]/R.std():+.2f}")
```

*Output:*

```
p=0.02  G=8: 85%  G=16: 72%  groups per mixed group (G=8): 6.7
p=0.10  G=8: 43%  G=16: 19%  groups per mixed group (G=8): 1.8
p=0.50  G=8: 1%  G=16: 0%  groups per mixed group (G=8): 1.0
p=0.90  G=8: 43%  G=16: 19%  groups per mixed group (G=8): 1.8
4 of 8 pass: mean only +0.50/-0.50  GRPO +1.00/-1.00
1 of 8 pass: mean only +0.88/-0.12  GRPO +2.65/-0.38
```

<div class="keyidea" markdown="1">

**Key idea**

GRPO learns only from groups with both right and wrong answers, and its two divisions, by the spread and by the length, quietly change what it optimizes. Keep mixed groups, subtract the mean without dividing, weight every token equally, and leave rare tokens room to grow.

</div>

**Its limits.** None of these fixes changes the basic shape of the method: every token of a response still gets the same credit, and the reward still has to come from a checker. The next page shows how far the method goes anyway, and what it takes to go beyond those two limits.

## References

Liu, Zichen, and others. 2025. "Understanding R1-Zero-Like Training: A Critical Perspective." *arXiv Preprint arXiv:2503.20783*.
{: #ref-liu2025drgrpo .csl-entry}

Yu, Qiying, and others. 2025. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." *arXiv Preprint arXiv:2503.14476*.
{: #ref-yu2025dapo .csl-entry}
