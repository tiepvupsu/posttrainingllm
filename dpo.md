---
layout: "section"
lang: "en"
title: "DPO: preferences without a reward model or RL"
slug: "dpo"
permalink: "/dpo"
---

[RLHF](rlhf-cost) works but is expensive: a reward model, a reference, and generation inside the training loop. *Direct Preference Optimization* (DPO) ([Rafailov and others 2023](#ref-rafailov2023)) removes the reward model and the generation. It aims at the same target as RLHF, from the same human comparisons, with a single loss on a fixed dataset, as simple to run as SFT.

## The idea

[The closed-form optimum](kl-optimum#prop:kl-optimum) says where RLHF ends up: for any reward $$r$$, the best policy under the KL penalty is $$\pi^\star\propto\pi_{\text{ref}}\,e^{r/\beta}$$. RLHF goes forward along this relationship: learn $$r$$ from comparisons, then use RL to move the policy toward $$\pi^\star$$. DPO goes backward: since the optimal policy and the reward determine each other, write the reward *in terms of the policy*, plug it into the [Bradley–Terry model](reward-model#the-bradleyterry-model), and fit the policy to the comparisons directly.

## The derivation

<div class="derivation" markdown="1">

**Step by step: from the KL-regularized optimum to DPO**

1. **Invert the optimum.** Take the log of $$\pi^\star=\pi_{\text{ref}}e^{r/\beta}/Z$$ and solve for the reward:

    $$
    r(s_0,\bm a)=\beta\log\frac{\pi^\star(\bm a\given s_0)}{\pi_{\text{ref}}(\bm a\given s_0)}+\beta\log Z(s_0).
    $$

2. **Substitute into Bradley–Terry.** The preference probability depends only on the reward *difference* between two responses to the same prompt, so the uncomputable $$\beta\log Z(s_0)$$ cancels:

    $$
    \Pr[\bm a_w\succ\bm a_l]=\sigma\Big(\beta\log\frac{\pi^\star(\bm a_w\given s_0)}{\pi_{\text{ref}}(\bm a_w\given s_0)}-\beta\log\frac{\pi^\star(\bm a_l\given s_0)}{\pi_{\text{ref}}(\bm a_l\given s_0)}\Big).
    $$

3. **Fit a policy instead of a reward.** Replace $$\pi^\star$$ by $$\pit$$ and maximize the likelihood of the observed preferences. The negative log-likelihood is the DPO loss below.

</div>

$$
\mathcal L_{\text{DPO}}(\theta)=-\E_{(s_0,\bm a_w,\bm a_l)}\Big[\log\sigma\Big(\beta\log\frac{\pit(\bm a_w\given s_0)}{\pi_{\text{ref}}(\bm a_w\given s_0)}-\beta\log\frac{\pit(\bm a_l\given s_0)}{\pi_{\text{ref}}(\bm a_l\given s_0)}\Big)\Big]. \label{eq:dpo}
$$

Compare it with [the reward-model loss](reward-model#eq:rm-loss): the same logistic loss on a score difference, with the score $$r_\phi(s_0,\bm a)$$ replaced by

$$
\hat r_\theta(s_0,\bm a)=\beta\log\frac{\pit(\bm a\given s_0)}{\pi_{\text{ref}}(\bm a\given s_0)},
$$

the *implicit reward*: how much more likely the policy has made a response than the reference had it, in nats, scaled by $$\beta$$. DPO trains a reward model whose parameters happen to be the policy's. The cancellation of $$Z$$ in step 2 is what makes this possible: $$Z$$ is a sum over every response, but a comparison involves only two responses to the same prompt.

## What the loss does

With $$h=\hat r_\theta(s_0,\bm a_w)-\hat r_\theta(s_0,\bm a_l)$$, the gradient of [](#eq:dpo) is

$$
\grad\mathcal L_{\text{DPO}}=-\beta\,\E\Big[\sigma(-h)\big(\grad\log\pit(\bm a_w\given s_0)-\grad\log\pit(\bm a_l\given s_0)\big)\Big].
$$

<div class="derivation" markdown="1">

**Step by step: the DPO gradient**

1. **Same shape as the reward-model loss.** For one pair, $$\ell=-\log\sigma(h)$$, so $$d\ell/dh=-(1-\sigma(h))=-\sigma(-h)$$ ([the gradient of the reward-model loss](reward-model#the-loss)).
2. **The margin's gradient.** $$\pi_{\text{ref}}$$ is frozen, so $$\grad h=\beta\big(\grad\log\pit(\bm a_w\given s_0)-\grad\log\pit(\bm a_l\given s_0)\big)$$.
3. **Chain rule.** Multiply the two.

</div>

In words: raise the log-probability of the preferred response, lower that of the other one, with weight $$\sigma(-h)$$, the probability the implicit reward currently assigns to the *wrong* order. Pairs already ordered correctly by a wide margin contribute little. Each term is the SFT direction on one response, with sign $$+$$ for the winner and $$-$$ for the loser.

<div class="example" markdown="1">

**Example: DPO on the discount prompt**

Take the comparison "A over B", $$\beta=0.1$$, and $$\pit=\pi_{\text{ref}}=(0.5,0.3,0.2)$$ at the start. Then $$h=0$$, the loss is $$\ln2=0.693$$, and the weight is $$\sigma(0)=0.5$$. With [the softmax score](policy-gradient#eq:softmax-score), $$\grad\log\pit(A)-\grad\log\pit(B)=(e_A-\pit)-(e_B-\pit)=(1,-1,0)$$: the update raises A's logit, lowers B's, and leaves C's alone.

After training moves the logits by $$(+0.5,-0.5,0)$$, the policy is $$(0.683,0.151,0.166)$$, the margin is $$h=0.1\big(\ln\tfrac{0.683}{0.5}-\ln\tfrac{0.151}{0.3}\big)=0.10$$, and the loss has fallen to $$0.644$$. Accuracy rose from $$0.50$$ to $$0.68$$ without sampling a single response. C was never compared, so its probability fell only slightly, from $$0.20$$ to $$0.17$$, through normalization: DPO learns only about the responses in its dataset.

</div>

*In code:*

```python
softmax = lambda z: np.exp(z) / np.exp(z).sum()
pi_ref = np.array([0.5, 0.3, 0.2]); beta = 0.1
theta = np.log(pi_ref) + np.array([0.5, -0.5, 0.0])
pi = softmax(theta)                     # after training
logratio = np.log(pi / pi_ref)          # per answer
h = beta * (logratio[0] - logratio[1])  # A over B
loss = -np.log(1 / (1 + np.exp(-h)))    # -log sigmoid(h)
print("pi =", pi.round(3), f" h={h:.2f}  loss={loss:.3f}")
```

*Output:*

```
pi = [0.683 0.151 0.166]  h=0.10  loss=0.644
```

## The role of the coefficient

$$\beta$$ is the same coefficient as in [the RLHF objective](kl-objective#eq:kl-rl), and it plays the same role: it sets how far the policy may move from the reference. In the loss it multiplies the log-ratios, so a larger $$\beta$$ reaches a given margin with a smaller change in the policy. Bringing one pair's loss down to $$0.2$$ needs $$h\approx1.5$$: a log-ratio gap of $$15$$ nats between winner and loser at $$\beta=0.1$$, but only $$3$$ nats at $$\beta=0.5$$. Values around $$0.1$$ are common.

## In practice

-   **Data.** The same comparison triples $$(s_0,\bm a_w,\bm a_l)$$ that would train a reward model; public sets include UltraFeedback and HH-RLHF.
-   **Models.** The policy (trained) and the reference (frozen), both started from the SFT model. The reference's log-probabilities depend only on the fixed data, so they can be computed once and the reference unloaded: in memory, DPO costs about the same as SFT.
-   **No generation.** Nothing is sampled during training.
-   **Settings.** Small learning rates, often below $$10^{-6}$$ for full fine-tuning of a 7B model, for one to three epochs.

The whole loss is a few lines:

```python
# logp_*: summed token log-probs of each response under the policy
# ref_*:  the same under the reference (precomputed)
h = beta * ((logp_w - ref_w) - (logp_l - ref_l))
loss = -F.logsigmoid(h).mean()
```

## Variants

| method | what changes |
|:--|:--|
| IPO ([Azar and others 2024](#ref-azar2023)) | a squared loss on the margin instead of $$-\log\sigma$$, so the margin cannot be pushed to infinity when one response always wins |
| KTO ([Ethayarajh and others 2024](#ref-ethayarajh2024)) | needs only "good" or "bad" labels on single responses, not pairs |
| ORPO ([Hong, Lee, and Thorne 2024](#ref-hong2024)) | no reference model and no separate SFT stage: the SFT loss plus a penalty on the odds ratio between chosen and rejected responses |
| SimPO ([Meng, Xia, and Chen 2024](#ref-meng2024)) | no reference model; the implicit reward is the length-normalized log-probability, plus a target margin |

## Offline versus online, and failure modes

The key difference from RLHF is not the loss but the *data*. DPO learns from a fixed set of comparisons, usually of responses from some other policy; the RL loop keeps sampling from the current policy and scoring what it actually writes. That shows up in four known failure modes:

-   **Both responses go down.** The loss depends only on the *difference* of log-ratios, so it can drop by lowering the loser a lot and the winner a little. Probability then flows to responses outside the dataset, which nobody judged.
-   **Length exploitation.** If preferred responses tend to be longer, the policy learns to be longer. SimPO's length normalization targets this.
-   **Overfitting fixed preferences.** When one response always wins, the loss keeps pushing the margin toward infinity; IPO caps it.
-   **Mistakes outside the data.** Mistakes the current policy makes, but the dataset never shows, are never corrected.

[The figure below](#fig:landscape-toy) continues [the toy experiment from the SFT page](sft#fig:sft-saturation) with several methods. Offline DPO on pairs sampled once from the SFT model improves the pass rate from $$0.56$$ to $$0.79$$, then flattens below online RL ($$0.90$$). *Online* or *iterative* DPO, which regenerates and relabels pairs from the current policy each round, closes much of the gap.

<figure id="fig:landscape-toy" markdown="1">

![Figure]({{ '/assets/figures/fig-1-1.png' | relative_url }})

<figcaption markdown="span">Post-training methods on a toy language model (8 prompts, 6-token completions, reward 1 if at least 4 tokens match a hidden target; 5 seeds). SFT on demonstrations that pass $$56\%$$ of the time converges to the demonstrator. From that SFT model: more SFT stays flat; training on the model’s own successes (expert iteration) and online RL both reach $$0.90$$; offline learning from a fixed set of preference pairs (DPO) reaches $$0.79$$. The SFT part of the run is [the figure on the SFT page](sft#fig:sft-saturation); expert iteration is [the rejection-sampling loop](rejection-sampling).</figcaption>
</figure>

<div class="keyidea" markdown="1">

**Key idea**

DPO is the reward-model loss with the reward replaced by $$\beta\log(\pit/\pi_{\text{ref}})$$. It aims at the same optimum as RLHF, with no reward model and no sampling, but learns only about the responses in its dataset.

</div>

**The vanilla method.** Precompute the reference's log-probabilities on a fixed set of preference pairs, then minimize [](#eq:dpo) with $$\beta\approx0.1$$ for one to three epochs.

**Its limits.** Offline data; length bias; and it still needs human comparisons, which are slow, expensive and unreliable for questions people cannot check. The next page lets a model provide them.

## References

Azar, Mohammad Gheshlaghi, and others. 2024. "A General Theoretical Paradigm to Understand Learning from Human Preferences." In *Proceedings of AISTATS*.
{: #ref-azar2023 .csl-entry}

Ethayarajh, Kawin, and others. 2024. "KTO: Model Alignment as Prospect Theoretic Optimization." *arXiv Preprint arXiv:2402.01306*.
{: #ref-ethayarajh2024 .csl-entry}

Hong, Jiwoo, Noah Lee, and James Thorne. 2024. "ORPO: Monolithic Preference Optimization Without Reference Model." *arXiv Preprint arXiv:2403.07691*.
{: #ref-hong2024 .csl-entry}

Meng, Yu, Mengzhou Xia, and Danqi Chen. 2024. "SimPO: Simple Preference Optimization with a Reference-Free Reward." *arXiv Preprint arXiv:2405.14734*.
{: #ref-meng2024 .csl-entry}

Rafailov, Rafael, and others. 2023. "Direct Preference Optimization: Your Language Model Is Secretly a Reward Model." In *Advances in Neural Information Processing Systems*.
{: #ref-rafailov2023 .csl-entry}
