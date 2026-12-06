---
layout: "section"
lang: "en"
title: "Summary"
slug: "basics-summary"
permalink: "/basics-summary"
---

-   Text is a sequence of tokens from a fixed vocabulary; a chat template lays out a conversation with special tokens for roles and the end of a turn. A base model continues documents; post-training makes it an instruct model.

-   A language model is a policy: state $$s_t$$ = the prompt and the tokens so far, action $$a_t$$ = the next token, $$\pit(a_t\given s_t)$$ = a softmax over the vocabulary. A response’s log-probability is the sum of its tokens’ log-probabilities, all computed in one forward pass; a mask keeps the tokens the model wrote.

-   Responses are sampled one token at a time. Temperature, top-$$k$$ and top-$$p$$ change the distribution; RL training samples at $$\tau=1$$ without truncation.

-   $$\mathrm{CE}=H+\KL$$: the next-token loss pulls the model toward the data in KL. The KL between two models is an expected sum of per-token log-ratios.

-   Expectations are estimated from samples with noise $$\sigma/\sqrt n$$, and the log-derivative trick turns their gradients into expectations too.

**The symbols to carry forward.** These are the ones every chapter uses.

| $$\text{Symbol}$$                 | Meaning                                                                                             |
|:----------------------------------|:----------------------------------------------------------------------------------------------------|
| $$s_0$$                           | the prompt                                                                                          |
| $$s_t,\ a_t$$                     | state (prompt plus tokens so far) and action (next token) at step $$t$$                             |
| $$\pit(a_t\given s_t)$$           | the model’s next-token probability; $$\theta$$ are its weights                                      |
| $$\bm a,\ \pit(\bm a\given s_0)$$ | a whole response and its probability [equation (2) in the next-token model](next-token#eq:seq-prob) |
| $$r,\ R$$                         | a reward for a response (from a checker, a person or a learned model)                               |
| $$\tau$$                          | a trajectory: states, actions and rewards of one episode    |

The letter $$\tau$$ also names the sampling temperature in this chapter; which one is meant is always clear from context.
