---
layout: "section"
lang: "en"
title: "Summary"
slug: "basics-summary"
permalink: "/basics-summary"
---

-   Pretraining teaches a model to predict the next token of huge amounts of text. It writes by sampling one token at a time until an end-of-sequence token. The result continues documents; post-training makes it follow a format, prefer good answers and refuse harmful ones, and needs far less compute than pretraining.

-   Text is a sequence of tokens from a fixed vocabulary; a chat template lays out a conversation with special tokens for roles and the end of a turn. A base model continues documents; post-training makes it an instruct model.

-   A language model is a policy: state $$s_t$$ = the prompt and the tokens so far, action $$a_t$$ = the next token, $$\pit(a_t\given s_t)$$ = a softmax over the vocabulary. A response’s log-probability is the sum of its tokens’ log-probabilities, all computed in one forward pass; a mask keeps the tokens the model wrote.

-   Responses are sampled one token at a time. Temperature, top-$$k$$ and top-$$p$$ change the distribution; RL training samples at $$\kappa=1$$ without truncation.

-   $$\mathrm{CE}=H+\KL$$: the next-token loss pulls the model toward the data in KL. The KL between two models is an expected sum of per-token log-ratios.

-   Expectations are estimated from samples with noise $$\sigma/\sqrt n$$, and the log-derivative trick turns their gradients into expectations too.

-   An estimate's error is squared bias plus variance. A little bias can be worth a large cut in variance, and halving the variance halves the samples needed.

**The symbols to carry forward** are listed, with links to where each is defined, in [Notation](notation).
