---
layout: "section"
lang: "en"
title: "Putting it together"
slug: "recipes"
permalink: "/recipes"
---

Part I introduced its methods one at a time, each fixing a limit of the one before: [SFT](sft), [rejection sampling](rejection-sampling), the [policy gradient](policy-gradient), [RL with a KL penalty](kl-objective), [GRPO](grpo), [RLHF](rlhf), [DPO](dpo), [AI feedback](ai-feedback), [distillation](distillation) and [best-of-$$N$$](best-of-n). Real systems combine them. This page shows how, gives a rule for when RL is worth its cost, and answers the question behind all of Part I: why can RL produce a model better than its demonstrations?

## The modern recipe

No frontier recipe uses one method. The common skeleton is

**pretrained model → SFT → preferences (DPO or RLHF) → RL with verifiers → rejection-sampling SFT → distillation**,

and real recipes repeat stages, merge them, or skip some:

-   **InstructGPT** (2022): SFT → reward model → PPO with a KL penalty.
-   **Llama 3** (2024): several rounds of SFT on rejection-sampled data plus DPO, each round generating new data from the previous round's model.
-   **Tülu 3** (2024): SFT → DPO → RLVR, with every stage's data and code released.
-   **DeepSeek-R1** (2025): a small SFT stage → reasoning RL with GRPO → rejection-sampling SFT → RL on verifiable and preference rewards, then distillation into smaller models.

Each stage plays to its strength. SFT is cheap and stable and gets the format and basic behavior right. The preference stage aligns style and helpfulness where only comparisons exist. RL with verifiers buys the largest capability gains where correctness can be checked. Rejection sampling recycles the best outputs of a stage as demonstrations for the next. Distillation moves the result into models cheap enough to serve.

<div class="example" markdown="1">

**Example: the discount prompt through a full pipeline**

Collecting the numbers from Part I, here is the discount prompt at each stage of a Tülu-style recipe:

| stage | $$\big(\pit(A),\pit(B),\pit(C)\big)$$ | accuracy |
|:--|:--:|:--:|
| [SFT](sft) on demonstrators | $$(0.50,\ 0.30,\ 0.20)$$ | $$0.50$$ |
| [DPO](dpo#what-the-loss-does) on "A over B" | $$(0.68,\ 0.15,\ 0.17)$$ | $$0.68$$ |
| [RLVR optimum](kl-optimum#the-running-example), $$\beta=1/3$$ | $$(0.95,\ 0.03,\ 0.02)$$ | $$0.95$$ |
| [distilled student](distillation#sequence-level-distillation-sft-on-the-teachers-answers) | $$\approx(0.95,\ 0.03,\ 0.02)$$ | $$\approx0.95$$ |

(For simplicity the RLVR row starts from the SFT model rather than the DPO model.) Each stage used a different signal: demonstrations, a comparison, an answer key, and the teacher's own outputs. For comparison, RLHF with $$r_\phi=(2,1,0)$$ reached $$0.78$$ ([where RLHF ends up](rlhf-hacking#where-rlhf-ends-up)), and best-of-$$4$$ from the SFT model with the answer key reached $$0.94$$ ([pass@N](best-of-n#how-much-it-helps-passn)).

</div>

## Do you need RL?

RL is the most expensive tool in Part I: it samples during training, needs a reward, and adds a KL to tune. Several cheaper methods reach part of the way.

| method | needs | limit (discount prompt) |
|:--|:--|:--|
| SFT | demonstrations | copies the demonstrator: $$0.50$$ |
| rejection sampling | a checker; sampling, then offline training | learns only from successes; stalls on prompts it never solves |
| DPO | fixed preference pairs | no new samples; $$0.68$$ from one "A over B" pair |
| distillation | a stronger teacher | capped by the teacher |
| best-of-$$N$$ | a checker when answering | $$N$$ times the serving cost; $$0.94$$ at $$N=4$$ |
| RL with a KL penalty | a reward; online sampling | $$0.95$$ at $$\beta=1/3$$, but costly, and a learned reward can be hacked |

A rule of thumb follows.

-   **Good demonstrations exist:** SFT or distillation.
-   **A checker exists and the model sometimes succeeds:** rejection sampling first, then RL with the same checker.
-   **Only comparisons exist:** DPO first; RLHF when online sampling pays for itself.
-   **Queries are rare or latency does not matter:** best-of-$$N$$ needs no training at all.

RL earns its cost when the model must get better than any demonstration it has.

## Why RL can go beyond the demonstrations

[SFT converges to its demonstrator](sft#prop:sft-ceiling): on the discount prompt, $$50\%$$. RL with the answer key took the same model to $$95\%$$. There are four reasons RL has no demonstration ceiling.

1.  **It optimizes the outcome, not the imitation.** The SFT target is the demonstrator; the RL target is the best policy for the reward, or $$\pi^\star\propto\pi_{\text{ref}}e^{R/\beta}$$ with a KL penalty. That reweights the reference toward high reward, so it is better than the reference whenever the reward varies over what the reference writes.
2.  **Judging is easier than producing.** Checking an answer, running a test, or saying which of two essays is better is often far easier than writing the best answer. Half the demonstrators of the discount prompt answered it wrongly, but an answer key, or even one comparison between A and B, still points the right way. RL turns this *generation–verification gap* into training signal.
3.  **It learns from its own mistakes.** RL trains on the policy's own samples, including failures, which a [baseline](pg-baselines) pushes down. That fixes the exposure bias of SFT and supplies negative signal that demonstrations cannot.
4.  **It can discover strategies no one demonstrated.** R1-Zero's long, self-checking reasoning was not in any demonstration; it was reinforced because it led to correct answers more often ([reasoning models](rlvr-limits)).

The limit runs the other way too. RL can only reinforce what the policy sometimes samples; a behavior with probability zero gets no gradient. That is why RL starts from a pretrained and fine-tuned model rather than from scratch, and why exploration and entropy matter so much in practice.

<div class="keyidea" markdown="1">

**Key idea**

SFT imitates a demonstrator and is capped by it. RL optimizes a reward and is capped only by what the policy can sample and what the reward can judge. Modern recipes use SFT to get into the right region, preference methods for style and helpfulness, RL with verifiers for capability, and distillation to make it cheap.

</div>

**Where Part II goes.** Every method in Part I treated a whole response as one action with one reward. Part II splits the response into tokens: states and values, the general policy gradient, the critic and GAE, PPO, and corrections for samples that come from an older policy.
