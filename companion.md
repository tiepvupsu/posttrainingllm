---
layout: "section"
lang: "en"
title: "How to use the companion"
slug: "companion"
permalink: "/companion"
---

The companion is the book with the derivations taken out. Its aim is to help you remember, for every post-training method, what it does, what its key equation says, and when it is the right tool. Each method gets one entry with the same fields:

-   **Idea**: the method in one sentence.
-   **Key equation**, followed by an *In words* box that reads it term by term.
-   **Pros** and **Cons**.
-   **Use it when**: the situation it fits.
-   **Typical failures**: what goes wrong in practice and what to look at.
-   **In the book**: links to the pages with the derivation, the worked examples and the code.

[The five ideas behind every method](companion-ideas) collects the equations that every method reuses; read it once, then any entry on its own. [Side by side](companion-compare) puts all the methods in a few tables.

## Notation

The same as the rest of the book ([Notation](notation)).

| symbol | meaning |
|:--|:--|
| $$s_0$$ | the prompt (the first state) |
| $$a_t$$ | the token generated at step $$t$$ (an action) |
| $$\bm a=(a_0,\dots,a_{T-1})$$ | a whole response |
| $$s_t=(s_0,a_0,\dots,a_{t-1})$$ | the prompt plus the tokens so far |
| $$\pit$$ | the policy being trained (the LLM) |
| $$\pi_{\text{ref}}$$ | a frozen copy, usually the SFT model |
| $$R(s_0,\bm a)$$ | the reward of a finished response |
| $$r_\phi$$, $$V_\psi$$ | a learned reward model; a learned critic |
| $$\beta$$ | the weight of the KL penalty |
| $$G$$ | the number of responses sampled per prompt (group size) |
| $$\sigma(x)$$ | the sigmoid $$1/(1+e^{-x})$$ |

## The running example

As in the book, one prompt: *"A shirt costs \$20 after a 20% discount. What was the original price?"* Three answers: A = \$25 (correct), B = \$24 (confident but wrong), C = \$16 (wrong). The SFT model answers $$(\pit(A),\pit(B),\pit(C))=(0.5,0.3,0.2)$$, a reward model scores them $$r_\phi=(2,1,0)$$, and the answer key gives $$R=(1,0,0)$$. Where an entry quotes an accuracy, it is the probability of answer A on this prompt.

## The pages

1.  [The five ideas behind every method](companion-ideas)
2.  [SFT and rejection sampling](companion-sft)
3.  [The policy gradient and the KL loop](companion-pg)
4.  [GRPO and its relatives](companion-grpo)
5.  [PPO with a critic](companion-ppo)
6.  [RLHF: a reward model from comparisons](companion-rlhf)
7.  [DPO and its relatives](companion-dpo)
8.  [AI feedback, distillation and best-of-N](companion-other)
9.  [Side by side](companion-compare)
