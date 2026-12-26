---
layout: "section"
lang: "en"
title: "Summary"
slug: "sft-and-rejection-sampling-summary"
permalink: "/sft-and-rejection-sampling-summary"
---

-   Post-training learns from [three kinds of signal](sft-and-rejection-sampling#three-kinds-of-signal): demonstrations, comparisons and rewards. This chapter used demonstrations and rewards.

-   [SFT](sft) is maximum likelihood on demonstrations, which is the same as minimizing the forward KL to the demonstrator. It therefore becomes [about as good as its demonstrations and no better](sft#what-sft-learns-the-demonstrator). It also suffers from [exposure bias](sft#exposure-bias): it trains on the demonstrator's prefixes but must continue its own.

-   [Rejection sampling](rejection-sampling), a form of expert iteration, samples several responses per prompt from the current model at temperature $$1$$, keeps those that pass a checker, fine-tunes on them, and repeats. The checker sets the quality bar, so the model can improve past its demonstrations, and training on its own responses reduces exposure bias.

-   Rejection sampling is only as good as its checker. It also learns nothing from the responses it throws away, so a prompt where every sample fails teaches it nothing.

Both methods minimize the same SFT loss; only the source of the responses differs. [The next chapter](policy-gradient-intro) keeps the failed samples too, and learns from them.
