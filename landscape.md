---
layout: "section"
lang: "en"
title: "Post-Training and Supervised Fine-Tuning"
slug: "landscape"
permalink: "/landscape"
---

**Part I in one page.** The first four chapters follow a single prompt through every major post-training method. Each method exists because the one before it hit a limit. Only this first chapter is on the site so far; the other three are being written.

1.  **This chapter.** [What post-training is for](goals): its goals and the signals it can learn from. [Supervised fine-tuning (SFT)](sft), which imitates good responses written by people and so can be no better than they are. [Sampling responses for training](generation): what training needs from responses the model writes itself, since every later method learns from them.

2.  **Learning from the model’s own samples.** **Rejection sampling** gets past the SFT cap with a checker: the model attempts the task and trains on its own successes. Treating one prompt as a **bandit** makes the setting precise, including noisy rewards. The **policy gradient** explains what rejection sampling optimizes and adds what it misses, learning from failures, and **baselines** make it less noisy. The chapter ends with exploration and with many prompts at once.

3.  **RL with a KL penalty.** Left alone, the policy gradient moves the model as far as the reward pulls it. A **KL penalty** to the starting model fixes that, with a closed-form optimum. **RL with verifiable rewards** and **GRPO** combine the pieces; this is how today’s reasoning models are trained. It needs a checker, and many tasks have none.

4.  **Learning from preferences, and beyond.** **RLHF** learns a reward from human comparisons and plugs it into the same loop, at the risk of reward hacking and a high cost. **DPO** gets a similar result with a simple offline loss. **AI feedback** replaces human labels with a model’s judgments. **Distillation** copies a strong model into a cheap one, and **best-of-$$N$$** trades training for inference compute. The chapter ends with how real recipes stack these stages, and why RL can exceed its demonstrations.

Later parts build the foundations underneath: states and values, the general policy gradient, actor–critic methods and PPO.

**The running example.** One prompt ties Part I together: “A shirt costs $20 after a 20% discount. What was the original price?” with three possible answers (A: $25, correct; B: $24, confident but wrong; C: $16). Every method is run on it with numbers small enough to check by hand.

What a pretrained model is, why it needs post-training, and how it samples text are in [Language Models as Policies](intro).
