---
layout: "section"
lang: "en"
title: "Side by side"
slug: "companion-compare"
permalink: "/companion-compare"
---

All the methods of the companion in a few tables: what each needs, what it is good and bad at, how to choose, and what a failing run usually means.

## What each method needs

| method | signal | models in memory | on or off policy |
|:--|:--|:--|:--|
| [SFT](companion-sft#supervised-fine-tuning-sft) | demonstrations | policy | off |
| [Rejection sampling](companion-sft#rejection-sampling-expert-iteration) | a checker | policy (+ checker) | on, per round |
| [REINFORCE, RLOO](companion-pg) | any reward | policy | on |
| [KL basic loop](companion-pg#rl-with-a-kl-penalty-the-basic-loop) | any reward | policy, reference | on |
| [GRPO](companion-grpo) | a verifier | policy, reference | on, a few reuse steps |
| [PPO-RLHF](companion-ppo) | a reward model | policy, critic, reference, reward model | on, a few epochs |
| [DPO](companion-dpo) | preference pairs | policy, reference | off (iterative: on) |
| [SimPO, ORPO](companion-dpo#dpos-relatives) | preference pairs | policy | off |
| [AI feedback](companion-other) | a judge model | as RLHF or DPO, + judge | either |
| [Distillation](companion-other#distillation) | a teacher | student (+ teacher) | off; on-policy variant |
| [Best-of-N](companion-other#best-of-n-spending-compute-at-inference) | a scorer at inference | policy, scorer | no training |

## Strengths, limits and the running example

| method | main strength | main limit | accuracy |
|:--|:--|:--|:--:|
| SFT | simple, stable | capped by the demonstrator | $$0.50$$ |
| Rejection sampling | reuses SFT, beats the cap | ignores failures | – |
| REINFORCE | unbiased, any reward | variance; one credit per response | – |
| KL basic loop | known target $$\pi_{\text{ref}}e^{r/\beta}$$ | tuning $$\beta$$; mode-seeking | $$0.95$$ |
| GRPO | no critic; a hard-to-hack reward | checkable tasks only; zero-signal groups | $$0.95$$ |
| PPO-RLHF | per-token credit; no checker needed | memory; the critic; reward hacking | $$0.78$$ |
| DPO | the cost of SFT | offline plateau; displacement; length | $$0.68$$ |
| AI feedback | cheap labels | the judge's bias, amplified | $$0.51$$ |
| Distillation | cheap transfer of capability | capped by the teacher | $$\approx0.95$$ |
| Best-of-N | no training | $$N$$ times the serving cost | $$0.94$$ |

Accuracy is the probability of the correct answer A on the running example, from the book: the KL loop and GRPO rows are the optimum with the answer key at $$\beta=1/3$$; PPO-RLHF the optimum with $$r_\phi=(2,1,0)$$ at $$\beta=1$$; DPO one "A over B" pair; AI feedback a judge that prefers the confident wrong answer B; best-of-N with $$N=4$$ and the answer key.

## Which one to pick

1.  Good demonstrations exist: **SFT** first, always. A stronger model exists: **distill**.
2.  Answers can be checked and the model sometimes gets them right: **rejection sampling** as the cheap first step, then **GRPO**, **RLOO** or **Dr. GRPO**.
3.  Only comparisons, small budget: **DPO**; **iterative DPO** if you can sample and judge each round.
4.  Only comparisons, and online optimization pays for itself: **RLHF with PPO**; plan for reward hacking.
5.  Labels too costly: **AI feedback**, after checking the judge against humans.
6.  No training budget, or as a baseline: **best-of-N**.

Real recipes chain them: SFT, then a preference stage (DPO or RLHF), then RL with verifiers, then distillation, with rejection sampling recycling the best outputs into the next round of SFT data ([Putting it together](recipes)).

## Symptoms and their usual causes

| symptom | usual cause | check or fix |
|:--|:--|:--|
| Training reward up, quality down | reward hacking (a learned reward, a lenient verifier) | a held-out judge; read samples; a larger $$\beta$$; a better reward |
| Responses keep growing | length bias in the reward or data; dividing by length per sequence | length-controlled metrics; Dr. GRPO; a length penalty |
| Entropy near $$0$$ | rewarding what the model already prefers | clip-higher; harder prompts; a KL anchor; check pass@$$k$$ |
| No learning on hard prompts | all-wrong groups; answers never sampled | an easier curriculum; a larger $$G$$; SFT or rejection sampling first |
| KL jumps, accuracy collapses | step too large; no clip; too many epochs | the clip; early stop on KL; a smaller learning rate |
| DPO loss falls, quality falls | likelihood displacement | log both log-ratios; an SFT term; IPO; early stop |
| The critic explains nothing | a sparse end-of-response reward on language | warm up the critic; $$\lambda=1$$; or drop it (GRPO) |
| Gains vanish across seeds | noise mistaken for an effect | several seeds; paired evaluation; a fixed budget |

## The one-paragraph version

SFT imitates and is capped by its demonstrator. Everything after it uses one equation, the policy gradient: make your own samples more likely in proportion to how much they beat a baseline. A KL penalty keeps the model near its reference, and its optimum, the reference reweighted by $$e^{r/\beta}$$, is what DPO solves in closed form. The methods differ in where the reward comes from (a checker, a reward model, a judge, a comparison), how the baseline is chosen (batch, group, leave-one-out, critic), and how much each batch is reused (once, or a few clipped steps). RL can go beyond its demonstrations because judging is easier than producing and it learns from its own failures, but it can only reinforce what the model sometimes samples, and only as far as the reward can be trusted.
