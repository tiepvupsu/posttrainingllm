---
layout: "section"
lang: "en"
title: "Summary"
slug: "landscape-summary"
permalink: "/landscape-summary"
---

-   Post-training turns a base model into an assistant using three signals: demonstrations, comparisons and rewards.

-   SFT is maximum likelihood on demonstrations, equivalent to minimizing forward KL to the demonstrator. It inherits the demonstrator’s quality and suffers exposure bias.

-   Training samples are drawn at temperature $$1$$, from the same distribution the loss uses. The generator and the trainer can disagree slightly, and responses cut off at the length limit need a rule.
