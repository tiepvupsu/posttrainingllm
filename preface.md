---
layout: "section"
lang: "en"
title: "Preface"
number: ""
slug: "preface"
permalink: "/"
---

<div class="pitfall" markdown="1">

**Work in progress**

This book is still being written, and for now it is mainly for my own learning. Chapters are first drafts: expect rough edges, gaps and mistakes, and pages that change without notice.{% if site.more_coming %} Chapters appear here one at a time, once they have been proofread; more are on the way.{% endif %}

</div>

Ten years ago, deep learning was still a green field. I was wrapping up my PhD and starting to look for a job, so I decided to review my machine learning knowledge and dig deeper into the intuition behind each algorithm. I found that the best way to learn something was to write it up and share it. At the time, machine learning was still new to most engineers and students in Vietnam, so I wrote in Vietnamese, for friends and students who lacked a reliable source to learn from.

My style was simple: build up from simple algorithms to more complex ones. For each algorithm I started from a problem and connected it to what I had already written. I explained how a new technique could do better and the intuition behind it, then proved it mathematically, and finally showed a working example with code.

The blog, *Machine Learning cơ bản*{:lang="vi"}, became popular far beyond my expectations and a common reference in machine learning courses at Vietnamese universities. The Facebook group I created now has more than 140,000 members, Vietnamese from all over the world, and the book that grew out of the blog is still an entry point for thousands of students and engineers.

I graduated, got a job and got married. I then chose to prioritize my first full-time job and my family, and never got a chance to continue writing. During that time, the blog kept receiving more and more attention, and the group I created became more and more active till today, with all kinds of ML and AI topics discussed.

In those ten years, transformers, diffusion models, ChatGPT and AI agents arrived and changed the field, and the way we learn and work, completely. Machine learning has been at the center of my own career: first as a computer vision research engineer at [Helm.ai](https://helm.ai/), then building large-scale models for display ads at Google, and now at Uber, where I build models for many of the Marketplace optimization problems. My jobs have not directly required knowledge of LLMs, but I kept reading about how everything is built and fine-tuned from a gigantic pretrained model. My passion for math and machine learning has not changed since college.

The family of techniques that attracts me most is post-training. A small amount of training after pretraining, and in particular a little reinforcement learning, changes how a huge model behaves, and can take it beyond the demonstrations it was given. The algorithms also form a natural staircase of complexity, from fine-tuning on examples to policy gradients, PPO and GRPO, that breaks into well-defined chapters. That is exactly the shape *Machine Learning cơ bản*{:lang="vi"} was written in.

What changed is how fast one person can learn. With AI agents, it is easier than ever to enter a new field, as long as you know how to ask. This site was written that way. I start with a question and ask an AI to explain it, then keep asking follow-up questions until everything is clear. When an answer needs something that deserves its own explanation, I move that material before the current chapter or section, so the pages follow one flow and leave no gaps. AI also helps me write, order the material, and handle the logistics of building this site. My main job is to ask the right questions. Knowing which questions to ask seems as important as knowing the answers, maybe more. I have no excuse left.

This time I am writing in English, for three reasons. Vietnamese students and engineers read English much better than they did ten years ago. Many of the new concepts are hard to translate, and a translation could make them harder to follow. And I would like this site to reach more people around the world.

So this site is the old habit again: learning a field by writing it up and sharing it. Its main purpose is simple, to share what I have learned. It follows the same style as the blog: each method starts from a problem, connects to what came before, explains the intuition behind the fix, proves it, and ends with code you can run.

## How to read this site
Part I follows a single prompt through every major post-training method and can be read on its own; the later parts, still first drafts, go deeper and closer to production. [Before You Start](intro) covers the basics that every later page builds on: tokens, sampling, cross-entropy and KL, and estimates from samples. Even if they are familiar, it is worth skimming it first for the notation and the running example.

*Tiep Vu*
