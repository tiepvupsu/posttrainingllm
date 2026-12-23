---
layout: "section"
lang: "en"
title: "Summary"
slug: "sft-and-rejection-sampling-summary"
permalink: "/sft-and-rejection-sampling-summary"
---

-   [Post-training](sft-and-rejection-sampling#three-kinds-of-signal) turns a base model into an assistant using three signals: demonstrations, comparisons and rewards.

-   [SFT](sft) is maximum likelihood on demonstrations, equivalent to minimizing forward KL to the demonstrator. It inherits the demonstrator’s quality and suffers exposure bias.

-   [Training samples](training-samples) are drawn at temperature $$1$$, from the same distribution the loss uses. The generator and the trainer can disagree slightly, and responses cut off at the length limit need a rule.

-   [Rejection sampling](rejection-sampling) (expert iteration, STaR, RAFT, ReST) is SFT on the model's own responses that pass a checker, so it can beat the demonstrations. It throws every failed sample away.

Both methods minimize the SFT loss; only the source of the responses changes. [The next chapter](policy-gradient-intro) keeps the model's own samples and learns from the failures too.
