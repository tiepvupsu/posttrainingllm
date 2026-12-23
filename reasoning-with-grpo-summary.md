---
layout: "section"
lang: "en"
title: "Summary"
slug: "reasoning-with-grpo-summary"
permalink: "/reasoning-with-grpo-summary"
---

-   [Verifiable rewards](rlvr) use a program's verdict, such as an answer match or unit tests, as the reward. They are much harder to hack than a learned reward, but a loophole in the program becomes the policy's target.

-   [GRPO](grpo) samples a group of answers per prompt and uses the group's mean as the baseline. It needs no critic and no reward model, and it reuses each batch with a clipped ratio.

-   [Dividing by the group's standard deviation](grpo#prop:group) changes the objective to $$\sum_{s_0}2\arcsin\sqrt{p(s_0)}$$. RLOO, which compares each answer with the average of the others, is unbiased for the pass rate.

-   [GRPO struggles](grpo-limits) when a group is all right or all wrong, which happens with probability $$p^G+(1-p)^G$$. Dividing by the length makes long wrong answers cheap, and the clip holds back rare tokens. Dr. GRPO removes the two divisions; DAPO keeps only mixed groups, averages over all tokens and raises the upper clip.

-   [Long runs](rlvr-limits) produce reasoning behavior without demonstrations of it. The loop's main limits are that every token gets the same credit and that most tasks have no checker.
