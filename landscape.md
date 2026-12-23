---
layout: "section"
lang: "en"
title: "Post-Training and Supervised Fine-Tuning"
slug: "landscape"
permalink: "/landscape"
---

[Before You Start](intro) explained what a pretrained model is, why it needs post-training, and how it samples text. This chapter starts Part I, which follows a single prompt through every major post-training method. Each method exists because the one before it hit a limit:

1.  **This chapter.** The rest of this page sets out [what post-training is for](#what-post-training-is-for) and [the three kinds of signal](#three-kinds-of-signal) it can learn from. [Supervised fine-tuning (SFT)](sft) uses the first signal: it imitates good responses written by people, so it can be no better than they are.

2.  **[Learning from the model’s own samples](samples).** Every later method learns from responses the model writes itself, so the chapter opens with [how to sample them for training](generation). **Rejection sampling** then gets past the SFT cap with a checker: the model attempts the task and trains on its own successes. Treating one prompt as a **bandit** makes the setting precise, including noisy rewards. The **policy gradient** explains what rejection sampling optimizes and adds what it misses, learning from failures, and **baselines** make it less noisy. The chapter ends with exploration and with many prompts at once.

3.  **[RL with a KL penalty](kl-rl).** Left alone, the policy gradient moves the model as far as the reward pulls it. A **KL penalty** to the starting model fixes that, with a closed-form optimum. **RL with verifiable rewards** and **GRPO** combine the pieces; this is how today’s reasoning models are trained. It needs a checker, and many tasks have none.

4.  **[Learning from preferences, and beyond](preferences).** **RLHF** learns a reward from human comparisons and plugs it into the same loop, at the risk of reward hacking and a high cost. **DPO** gets a similar result with a simple offline loss. **AI feedback** replaces human labels with a model’s judgments. **Distillation** copies a strong model into a cheap one, and **best-of-$$N$$** trades training for inference compute. The chapter ends with how real recipes stack these stages, and why RL can exceed its demonstrations.

Part I treats a whole response as one action with one reward. Part II then splits the response into tokens and builds the foundations underneath: [states and values](rl-basics), [the general policy gradient](pg), [actor–critic methods](ac), [PPO](ppo) and [off-policy corrections](off-policy).

**The running example.** One prompt ties Part I together, the [discount prompt](next-token#running-example): “A shirt costs $20 after a 20% discount. What was the original price?” with three possible answers, A ($25, correct), B ($24, confident but wrong) and C ($16). Every method is run on it with numbers small enough to check by hand, starting from a model that gives the three answers probabilities $$(0.5,0.3,0.2)$$.

## What post-training is for

Post-training changes which continuations a pretrained model prefers, while keeping what pretraining taught it ([Before You Start](intro#post-training-makes-it-useful)). Its goals, roughly in the order the field took them on, are:

1.  **Instruction following and format**: answer the question, in the requested format, as an assistant rather than a document.

2.  **Helpfulness and harmlessness**: prefer answers people judge better, and refuse genuinely harmful requests.

3.  **Reasoning**: solve multi-step problems correctly, often by thinking at length before answering.

4.  **Agency**: use tools, browse, write and run code, across many turns.

## Three kinds of signal

To reach these goals, post-training can learn from three kinds of signal, and every method in Part I is a way of using one or more of them:

-   **Demonstrations**: examples of good responses $$(s_0,\bm a)$$, written by people or by a stronger model.

-   **Comparisons**: judgments that response $$\bm a_w$$ is better than $$\bm a_l$$ for prompt $$s_0$$.

-   **Rewards**: a score $$R(s_0,\bm a)$$, from a learned model, a rubric, a unit test or an answer checker.

<div class="example" markdown="1">

**Example: the three signals on the running example**

Each signal looks different on the discount prompt. A *demonstration* is an annotator writing out one of the three answers. A *comparison* is an annotator saying “A is better than B.” A *reward* is an answer key returning $$R=(1,0,0)$$ for (A, B, C).

</div>

The simplest signal to use is the first one: show the model good responses and train it to produce them. That is [supervised fine-tuning](sft), the next page.
