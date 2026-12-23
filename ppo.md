---
layout: "section"
lang: "en"
title: "Trust Regions and PPO"
slug: "ppo"
permalink: "/ppo"
---

[Policy gradients](pg-many-steps) and [GAE](gae) give good estimates of which way to move. They do not say how far. In RL a step that goes too far is worse than one bad update: the damaged policy collects the next batch of data.

This chapter is about controlling the size of a policy update. It starts from the theory, which says to limit how much the policy changes rather than how much its parameters change, and ends with PPO, a simple approximation of that idea and the algorithm behind RLHF.
