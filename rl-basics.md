---
layout: "section"
lang: "en"
title: "From One Action to Many"
slug: "rl-basics"
permalink: "/rl-basics"
---

Part I treated a whole response as one action with [one reward](policy-gradient#the-goal). That was enough to derive the policy gradient, GRPO, RLHF and DPO, but it hides two things that matter in practice.

The first is which token deserved the credit. Some tokens decide the outcome and others do not, but with one reward per response every token gets the same weight. A response with a good method and an arithmetic slip is pushed down as a whole. The second is that actions can change the world. An agent that calls a tool, runs code or talks with a user changes what it sees next, so its choices have consequences beyond the current reward.

This chapter lets each token, or each turn of a conversation, be an action of its own, and asks how much credit each one deserves. It follows Part 1 of OpenAI's *Spinning Up* ([Achiam 2018](#ref-achiam2018spinningup)), with the same notation, so the two can be read side by side.

## References

Achiam, Joshua. 2018. "Spinning Up in Deep Reinforcement Learning." OpenAI. spinningup.openai.com.
{: #ref-achiam2018spinningup .csl-entry}
