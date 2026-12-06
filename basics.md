---
layout: "section"
lang: "en"
title: "Language Models as Policies"
slug: "basics"
permalink: "/basics"
---

> *Every method on this site does something with one quantity: $$\pit(a_t\given s_t)$$, the probability that the model writes token $$a_t$$ after the text $$s_t$$. This chapter says what that quantity is, how a model produces text with it, and the few facts about probability that the later pages use without stopping.*

**Skip this chapter if you know it.** If you have trained or sampled from a transformer language model, and cross-entropy, KL divergence and Monte Carlo estimates are familiar, go straight to [Post-Training and Supervised Fine-Tuning](landscape#ch:landscape) and come back when a reference sends you here.

**The story of this chapter.**

1.  **Tokens and templates ([Tokens, templates, and base versus instruct models](tokens#sec:tokens)).** A model reads and writes tokens from a fixed vocabulary. A chat template turns a conversation into one token sequence, with special tokens for roles and for the end of a turn.

2.  **The next-token model ([The next-token model: what $$\pit (a_t\given s_t)$$ means](next-token#sec:next-token)).** Logits, a softmax, and $$\pit(\cdot\given s_t)$$: the model as a policy whose state is the text so far and whose action is the next token. A response’s probability is a product, its log-probability a sum, and one forward pass gives every term.

3.  **Sampling ([Sampling a response](sampling#sec:generation)).** How a response is drawn token by token; temperature, top-$$k$$, top-$$p$$ and greedy decoding; and which settings are used for training, for building data and for evaluation.

4.  **Cross-entropy, entropy and KL ([Cross-entropy, entropy and KL](entropy-kl#sec:info-basics)).** The training loss, the spread of a distribution and the distance between two of them, and the identity that ties them together.

5.  **Expectations and estimates ([Expectations and Monte Carlo estimates](monte-carlo#sec:mc-basics)).** Most quantities in RL are averages we estimate from samples. How noisy those estimates are, and a first look at the trick that turns a sample into a gradient.

[Post-Training and Supervised Fine-Tuning](landscape#ch:landscape) then starts post-training proper with supervised fine-tuning.

**Code.** Short NumPy snippets compute the examples: temperature and top-$$p$$ in [Sampling a response](sampling#sec:generation), entropy, cross-entropy and KL in [Cross-entropy, entropy and KL](entropy-kl#sec:info-basics), and Monte Carlo estimates and the log-derivative trick in [Expectations and Monte Carlo estimates](monte-carlo#sec:mc-basics).
