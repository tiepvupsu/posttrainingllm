---
layout: "section"
lang: "en"
title: "Training Reasoning Models with GRPO"
slug: "reasoning-with-grpo"
permalink: "/reasoning-with-grpo"
---

[The basic RL loop](basic-loop) raises a reward without drifting far from the starting model, and it works with any reward. What can we do when a program can check the answer? This chapter uses the checker as the reward and refines the loop into GRPO, the algorithm behind DeepSeek-R1 and many open reasoning models since.

The two ideas are separate. *Verifiable rewards* say where the reward comes from. *GRPO* says how to use it: compare each answer with the others to the same prompt. They are used together because a checker makes it cheap to score many answers per prompt.
