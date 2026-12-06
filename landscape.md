---
layout: "section"
lang: "en"
title: "Post-Training and Supervised Fine-Tuning"
slug: "landscape"
permalink: "/landscape"
---

> *A pretrained model has read most of the internet and can continue any text, but it does not yet know which continuation you want. Post-training is everything done after pretraining to make it follow instructions, prefer good answers to plausible ones, and reason its way to correct results.*

**Part I in one page.** The first four chapters follow a single prompt through every major post-training method. They tell one story: each method exists because the previous one hit a limit. Only this first chapter is on the site so far; the other three are being written.

1.  **This chapter.** What post-training is for ([What post-training is for](goals#sec:posttraining-goals)); **SFT**, which imitates good responses written by people and is capped by them ([Supervised fine-tuning (SFT)](sft#sec:sft)); and what training needs from the responses a model **generates**, since every later method learns from responses the model produces itself ([Sampling responses for training](generation#sec:gen-training)).

2.  **Learning from the model’s own samples.** **Rejection sampling** gets past the SFT cap with a checker: the model attempts the task and trains on its own successes. Treating one prompt as a **bandit** makes the setting precise, including noisy rewards. The **policy gradient** explains what rejection sampling optimizes and adds what it misses, learning from failures, and **baselines** make it less noisy. The chapter ends with exploration and with many prompts at once.

3.  **RL with a KL penalty.** Left alone, the policy gradient moves the model as far as the reward pulls it. A **KL penalty** to the starting model fixes that, with a closed-form optimum. **RL with verifiable rewards** and **GRPO** combine the pieces; this recipe produced today’s reasoning models. But many tasks have no checker.

4.  **Learning from preferences, and beyond.** **RLHF** learns a reward from human comparisons and plugs it into the same loop, at the risk of reward hacking and a high cost. **DPO** gets a similar result with a simple offline loss. **AI feedback** replaces human labels with a model’s judgments. **Distillation** copies a strong model into a cheap one, and **best-of-$$N$$** trades training for inference compute. The chapter ends with how real recipes stack these stages, and why RL can exceed its demonstrations.

Later parts build the foundations underneath: states and values, the general policy gradient, actor–critic methods and PPO.

**The running example.** One prompt ties Part I together: “A shirt costs $20 after a 20% discount. What was the original price?” with three possible answers (A: $25, correct; B: $24, confident but wrong; C: $16). It is followed through every method with numbers small enough to check by hand.

**The story of this chapter.** We start with a pretrained model that continues text well but does not know which continuation we want, and ask what post-training should change and which signals it can learn from ([What post-training is for](goals#sec:posttraining-goals)). The first and simplest signal is demonstrations: SFT trains on them, and we see both why it works and why it is capped ([Supervised fine-tuning (SFT)](sft#sec:sft)). Finally we look at what training needs from sampled responses, because from the next chapter on the model learns from its own samples, and the details of sampling change what training computes ([Sampling responses for training](generation#sec:gen-training)). How a model samples, and what $$\pit(a_t\given s_t)$$ means, is in [Language Models as Policies](basics#ch:basics).
