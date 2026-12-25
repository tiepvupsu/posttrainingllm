---
layout: "section"
lang: "en"
title: "Preface"
number: ""
slug: "preface"
permalink: "/"
---

Ten years ago, I started a blog to teach myself machine learning by writing it up. I wrote in Vietnamese, for friends and students who had no reliable source to learn from. *Machine Learning cơ bản*{:lang="vi"} grew far beyond that. It became a common reference in machine learning courses at Vietnamese universities, it grew into a book, and its Facebook group now has more than 140,000 members.

Then came a job, a family, and ten years in which transformers, diffusion models, ChatGPT and AI agents completely changed the field. I never found the time to continue writing. This site is the old habit again, on the topic that attracts me most today: *post-training*, the small amount of training that turns a raw language model into a useful one.

## Who this site is for

This site is for readers who know basic machine learning, probability and some Python, and who want to understand post-training from first principles, not just run it. You do not need to know reinforcement learning. By the end of each chapter, you should be able to derive its methods, explain why they work and where they fail, and run them on a small model.

## Why post-training

Post-training has a surprising amount of power for its size. A little training after pretraining, and in particular a little reinforcement learning, changes how a huge model behaves and can take it beyond the examples it was shown.

It is also a pleasure to learn. The algorithms form a natural staircase, from fine-tuning on examples to policy gradients, PPO and GRPO, where each step fixes a problem left by the one before. That is the shape *Machine Learning cơ bản*{:lang="vi"} was written in, and this site keeps its style: start from a problem, connect it to what came before, build the intuition for a fix, prove it, and end with code you can run.

## How it was written

I have spent my career in machine learning, in computer vision at [Helm.ai](https://helm.ai/), then in ads at Google and marketplace optimization at Uber, but not on language models. I learned this material by writing this site, so the questions that confused me are still fresh, and the pages try to answer them in the order they came up.

I learned it with AI. I start with a question, ask an AI to explain, and keep asking until everything is clear. When an answer needs something that deserves its own explanation, I put that explanation first, so the pages leave no gaps. AI also helps me write, order the material and build the site. I follow every derivation and run every notebook myself, and any mistakes that remain are mine.

I write in English this time, so that the site can reach more people and stay close to the terms the field uses.

It has never been easier for one person to enter a new field, as long as they know how to ask. Knowing which questions to ask seems as important as knowing the answers, maybe more. I have no excuse left.

## How to read this site

The site follows a single prompt through post-training methods, from the simplest to more advanced ones. If you are new to the topic, read the pages in order, because each builds on the ones before it. If you already know some of it, start anywhere: each page links back to the ideas it uses. New chapters are added as they are finished.

[Before You Start](intro) covers the basics that every later page uses: tokens, sampling, cross-entropy and KL, and estimates from samples. Even if these are familiar, skim it first for the notation and the running example.

*Tiep Vu*
