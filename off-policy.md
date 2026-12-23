---
layout: "section"
lang: "en"
title: "Off-Policy Corrections"
slug: "off-policy"
permalink: "/off-policy"
---

[PPO](ppo) reuses a batch for a few steps, so by the later steps the samples come from a slightly older policy than the one being trained. In a real RL system for language models the gap is there from the start: the program that generates the samples is not the program that trains, and it is often a step or two behind.

This chapter measures how far off the samples are, what that does to the gradient, and how to correct for it. The main tool is the [importance weight](many-prompts#evaluating-one-policy-with-anothers-samples) from Part I, now applied to whole responses.
