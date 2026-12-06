---
layout: "section"
lang: "en"
title: "Summary"
slug: "landscape-summary"
permalink: "/landscape-summary"
---

-   Post-training turns a text simulator into an assistant using three signals: demonstrations, comparisons and rewards.

-   SFT is maximum likelihood on demonstrations, equivalent to minimizing forward KL to the demonstrator. It inherits the demonstrator’s quality and suffers exposure bias.

-   A response is generated one token at a time; its log-probability is the sum of token log-probabilities. Training samples are drawn at temperature $$1$$, from the same distribution the loss uses.
