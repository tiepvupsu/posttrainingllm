---
layout: "section"
lang: "en"
title: "The Policy Gradient"
slug: "policy-gradient-intro"
permalink: "/policy-gradient-intro"
---

[Rejection sampling](rejection-sampling) showed that a model can improve on its own samples: score them with a checker, keep the ones that pass, fine-tune on those. The samples that fail are thrown away. Can we also learn from the bad samples?

This chapter derives the *policy gradient*, which does: it raises the probability of samples that do better than average and lowers the probability of those that do worse. Rejection sampling turns out to be a special case of it, and every RL method in the later chapters builds on it.
