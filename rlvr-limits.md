---
layout: "section"
lang: "en"
title: "Reasoning models and the limits of the loop"
slug: "rlvr-limits"
permalink: "/rlvr-limits"
---

[GRPO](grpo) with a [verifier](rlvr) is the whole recipe behind the first open reasoning models. This page summarizes what long runs of it produced, and lists what the loop still cannot do, each limit with the method that addresses it.

## What long RLVR runs produce

DeepSeekMath introduced GRPO ([Shao and others 2024](#ref-shao2024)), and DeepSeek-R1 ([DeepSeek-AI 2025](#ref-deepseek2025)) showed what long RLVR runs can do.

-   **R1-Zero** applied GRPO directly to a base model, with only answer-correctness and format rewards. Long chains of thought, checking its own work and backtracking emerged during training, without any demonstrations of them: they were reinforced because they led to correct answers more often.
-   **R1** used several stages: a small SFT set of long reasoning traces for readability, large-scale reasoning RL, then rejection sampling from the RL model to build a broad SFT set, then a final RL stage with both verifiable and preference rewards.

OpenAI's o1 had shown similar reasoning gains a few months earlier, without publishing its method.

## What the loop still cannot do

| limitation | what addresses it |
|:--|:--|
| **Only checkable tasks.** Writing, advice and conversation have no answer key. | A reward learned from human comparisons: RLHF, in the next chapter. |
| **Coarse credit.** One number for the whole response; every token gets the same weight. | A learned critic that predicts the reward token by token (below), as in PPO. |
| **Each sample used a few times at most.** Generation is the expensive part. | Reusing a batch with the importance ratio, as in PPO. |
| **No principled limit on the step.** One large step can wreck the policy. | Trust regions: TRPO, and PPO's clip. |
| **No signal from all-same groups.** Hard prompts give all-fail groups. | Sampling extra responses and keeping only mixed groups, as in DAPO ([Yu and others 2025](#ref-yu2025dapo)). |
| **Verifier loopholes.** The policy finds them. | Careful verifiers, tested like production code. |
| **Long responses.** Reasoning runs to thousands of tokens. | Efficient generation and asynchronous training. |

## What a critic is

The second row needs a new object. The policy writes the response; a *critic* is a second network that watches it being written and, partway through, predicts the reward the finished response will probably get. On the discount prompt written as two decisions, a method ("divide" or "multiply") and then a number ([Values and advantages](values#credit-per-token) works this version out in Part II), after the model has written "divide", a critic might say "from here, expect about $$0.83$$." Each token is then judged by how much it changed that prediction: "divide" raised it from $$0.5$$ to $$0.83$$, so it earns $$+0.33$$, while writing "$24" dropped it from $$0.83$$ to $$0$$, so it earns $$-0.83$$. The policy (the *actor*) and the critic together make an *actor–critic* method; PPO is one. GRPO has no critic: its group average plays the same role, but only once per response.

A critic is easy to confuse with the checker, since both output a number about a response. They do different jobs:

-   **The checker** (or a reward model) *scores a finished response*. Its score is the target, and it is fixed during training.
-   **The critic** *predicts* that score from a *partial* response. It is a learned, moving estimate, trained during RL to match the rewards that actually arrive.

These fixes are less exotic than their names suggest. RLOO, which is close to the basic loop, matches or beats PPO for RLHF while being simpler and cheaper ([Ahmadian and others 2024](#ref-ahmadian2024)). Part II builds the critic, the trust region and PPO from first principles.

<div class="keyidea" markdown="1">

**Key idea**

With a trustworthy checker, the basic loop and GRPO are enough to train strong reasoning models. Their main limit is that most tasks have no checker.

</div>

Most of what people ask an assistant has no answer key. For those tasks, people can still compare two responses and say which is better. The next chapter learns a reward from such comparisons and plugs it into the same loop.

## References

Ahmadian, Arash, and others. 2024. "Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs." In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*.
{: #ref-ahmadian2024 .csl-entry}

DeepSeek-AI. 2025. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning." *arXiv Preprint arXiv:2501.12948*.
{: #ref-deepseek2025 .csl-entry}

Shao, Zhihong, and others. 2024. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." *arXiv Preprint arXiv:2402.03300*.
{: #ref-shao2024 .csl-entry}

Yu, Qiying, and others. 2025. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." *arXiv Preprint arXiv:2503.14476*.
{: #ref-yu2025dapo .csl-entry}
