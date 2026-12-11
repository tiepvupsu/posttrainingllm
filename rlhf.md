---
layout: "section"
lang: "en"
title: "RLHF: the pipeline"
slug: "rlhf"
permalink: "/rlhf"
---

For tasks without an answer key, the only signal may be people comparing two responses. *Reinforcement learning from human feedback* (RLHF) ([Christiano and others 2017](#ref-christiano2017); [Stiennon and others 2020](#ref-stiennon2020); [Ouyang and others 2022](#ref-ouyang2022)) uses those comparisons to *learn* a checker: a neural network $$r_\phi(s_0,\bm a)$$, the *reward model*, that reads a prompt and a complete response and returns one score. The policy is then trained with RL to earn high scores from it.

## Three stages

The InstructGPT recipe ([Ouyang and others 2022](#ref-ouyang2022)) has three stages, each with its own data and its own trained model:

| stage | what is trained, on what data | result |
|:--|:--|:--|
| 1. SFT | the pretrained model, on demonstrations ([SFT](sft)) | $$\pi_{\text{SFT}}$$ |
| 2. Reward model | a copy of $$\pi_{\text{SFT}}$$ with a one-number output, on human comparisons | $$r_\phi$$, then frozen |
| 3. RL | the policy $$\pit$$, started from $$\pi_{\text{SFT}}$$, on its own samples scored by $$r_\phi$$ | the final model |

The SFT model is used three ways later: it initializes the reward model in stage 2, it initializes the policy in stage 3, and a frozen copy of it is the [reference policy](kl-objective#reward-minus-a-kl-penalty) $$\pi_{\text{ref}}$$ that anchors the policy during RL. In the running example all three start at $$(0.5,0.3,0.2)$$.

<div class="example" markdown="1">

**Example: the pipeline on the discount prompt**

1.  **SFT** gives $$(0.5,0.3,0.2)$$: correct half the time.
2.  **Comparisons.** Labelers see pairs of answers and usually prefer A to B and B to C. A reward model fit to their choices scores the answers $$r_\phi=(2,1,0)$$. Nobody told it that A is *correct*; it learned that people prefer A.
3.  **RL** with the [KL-regularized objective](kl-objective) and $$r_\phi$$ as the reward moves the policy toward A: at $$\beta=1$$ it ends at $$(0.78,0.17,0.04)$$ ([RL against a learned reward](rlhf-hacking#where-rlhf-ends-up)).

</div>

## RLHF names a reward source, not an algorithm

"RLHF" names the *pipeline* and, above all, the *source of the reward*: a model trained on human comparisons. It does not name a training algorithm. Stage 3 needs an RL optimizer, and different systems use different ones: InstructGPT used PPO, so it is "RLHF with PPO"; a reasoning model trained with GRPO and a verifier is "RLVR with GRPO".

| | where the reward comes from |
|:--|:--|
| RLHF | a learned reward model, fit to human comparisons, frozen during RL |
| RLVR | a program: unit tests, an answer key; nothing is learned |

PPO and GRPO are optimizers; RLHF and RLVR are reward sources. [The basic loop](basic-loop) is the stage-3 algorithm that all of these optimizers refine.

<div class="keyidea" markdown="1">

**Key idea**

RLHF is SFT, then a reward model learned from human comparisons, then the same KL-regularized RL loop with the reward model in place of the verifier.

</div>

The new piece is stage 2. The next page shows how a score is learned from comparisons.

## References

Christiano, Paul F., and others. 2017. "Deep Reinforcement Learning from Human Preferences." In *Advances in Neural Information Processing Systems*.
{: #ref-christiano2017 .csl-entry}

Ouyang, Long, and others. 2022. "Training Language Models to Follow Instructions with Human Feedback." In *Advances in Neural Information Processing Systems*.
{: #ref-ouyang2022 .csl-entry}

Stiennon, Nisan, and others. 2020. "Learning to Summarize with Human Feedback." In *Advances in Neural Information Processing Systems*.
{: #ref-stiennon2020 .csl-entry}
