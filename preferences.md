---
layout: "section"
lang: "en"
title: "Learning from Preferences, and Beyond"
slug: "preferences"
permalink: "/preferences"
---

[The previous chapter](reasoning-with-grpo) trained a model with a program that checks its answers. Most tasks have no such program: nothing can look up whether an email is polite or an explanation is clear. But people can say which of two answers is better, and that turns out to be enough.

This chapter first turns those comparisons into a reward and plugs it into the same [RL loop](basic-loop). That works, but it is expensive, and a learned reward can be fooled. So the rest of the chapter looks for cheaper ways to get similar behavior, and ends with how real recipes combine the methods of Part I.
