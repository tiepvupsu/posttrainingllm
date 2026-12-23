---
layout: "section"
lang: "en"
title: "Actor–Critic and GAE"
slug: "ac"
permalink: "/ac"
---

[REINFORCE](reinforce), from the previous chapter, waits until the end of an episode and then credits every action with what happened afterwards. That credit is right on average, but it is noisy: an action is praised or blamed for everything that came later, including luck.

An *actor–critic* method lets a second learned model, the *critic*, judge each action as soon as it is taken. The critic predicts the [value](values) of a state, so its predictions before and after an action say how much that action helped. This is less noisy, but it is only as good as the critic. This chapter trains the critic, turns its predictions into advantages, and shows the one knob, $$\lambda$$, that trades the critic's errors against the noise of sampled returns.
