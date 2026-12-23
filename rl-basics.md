---
layout: "section"
lang: "en"
title: "From One Action to Many"
slug: "rl-basics"
permalink: "/rl-basics"
---

Part I treated a whole response as one action with one reward ([the bandit view](bandit)). That was enough to derive the policy gradient, RLHF, DPO and GRPO, but it hides two things that matter in practice.

-   **Which token deserved the credit.** Some tokens decide the outcome and others do not, but with one reward per response every token gets the same weight. A response with a good method and an arithmetic slip is pushed down as a whole.
-   **Actions that change the world.** An agent that calls a tool, runs code or talks with a user changes what it sees next. Its choices have consequences beyond the current reward.

This chapter lets each token, or each turn of a conversation, be an action of its own, and asks how much credit each one deserves.

**The story of this chapter.**

1.  **[The loop and the MDP](mdp).** States, actions, and transitions that may depend on what the agent did. Writing a response is the special case where the transition appends the token.

2.  **[Return](return).** The reward of a long episode is spread over time; the reward-to-go collects what is still to come.

3.  **[Values and advantages](values).** "How good is it to be *here*, partway through a response?" is a value. The difference between two values is an advantage, and it gives each token its own credit. This is the heart of the chapter.

4.  **[The Bellman equation](bellman).** Values satisfy a one-step equation, so they can be learned from one step of experience at a time.

5.  **[Why not learn values and act greedily?](why-not-q)** Classic RL learns the value of every action and picks the best one. For language models this fails, so values are used only to help a policy.

The chapter follows Part 1 of OpenAI's *Spinning Up* ([Achiam 2018](#ref-achiam2018spinningup)), with the same notation, so the two can be read side by side.

**The running example.** The [discount prompt](next-token#running-example), now written as two decisions: first a method ("divide" or "multiply"), then a final number.

## References

Achiam, Joshua. 2018. "Spinning Up in Deep Reinforcement Learning." OpenAI. spinningup.openai.com.
{: #ref-achiam2018spinningup .csl-entry}
