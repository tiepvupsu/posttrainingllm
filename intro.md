---
layout: "section"
lang: "en"
title: "Introduction"
slug: "intro"
permalink: "/intro"
---

## What a pretrained model does

A language model such as GPT reads and writes text as a sequence of *tokens*: short pieces of text, such as a word, part of a word or a punctuation mark, each taken from a fixed list called the *vocabulary*.

*Pretraining* shows the model an enormous amount of text, trillions of tokens from the web, books and code, and trains it on a single task: given the tokens so far, called the *prefix*, predict the next token. The prediction is not one token but a probability for every token in the vocabulary. After the prefix "The capital of France is", a well-trained model might give " Paris" a probability of $$0.9$$ and spread the remaining $$0.1$$ over thousands of other tokens. Note that " Paris" is a single token and includes the leading space, so it is a different token from "Paris" without the space. In the Qwen2.5-0.5B tokenizer, for example, " Paris" has ID 12095 and "Paris" has ID 59604. To predict well across that much text, the model has to learn how text is distributed: grammar, facts, styles of writing, the structure of code, the way an argument usually goes on. The result is called a *pretrained* or *base* model. The name GPT says this: a *generative pretrained transformer*.

## How a model writes text

The model predicts one token at a time, so it writes by repeating one step. Given an input text, the *prompt*:

1.  Compute the probabilities of the next token, given the prompt and the tokens written so far.

2.  Draw one token at random according to those probabilities (*sample* it).

3.  Append the token to the text and go back to step 1.

The loop stops when the model samples a special *end-of-sequence* (eos) token, which means "the text ends here", or when the text reaches a length limit. Everything a language model writes comes out of this loop. Post-training never changes the loop; it changes the probabilities the loop samples from. [Sampling a response](sampling) goes through this loop in more detail, with the settings that control how each token is drawn.

## What a pretrained model does not do

A pretrained model writes fluent, human-like text, but it was trained to continue documents, not to help anyone. Three gaps follow.

-   **It does not follow a format.** Given the question "A shirt costs $20 after a 20% discount. What was the original price?", it continues the way a document would. It may answer, or, as a worksheet would, write three more word problems. It does not know it is meant to be an assistant in a chat, or when its turn is over.

-   **It does not tell good from bad.** It reproduces what it read, including harmful instructions, toxic language and confident mistakes. Nothing in pretraining says which continuations are wanted.

-   **It gives the typical answer, not the correct one.** On a hard multi-step problem it writes what a typical document would say next, which is often a plausible but wrong answer.

## Post-training makes it useful

*Post-training* is everything done to a model after pretraining to make it useful: answer in a chat format and stop, follow instructions, prefer correct and helpful answers, refuse harmful requests, work through hard problems step by step before answering, and use tools, such as searching the web or running code. It teaches the model little new knowledge. It mostly changes which of the continuations the model can already write it prefers.

The methods differ in what they learn from. The simplest shows the model good responses and trains it to imitate them. Many of the most powerful ones, discussed in later chapters, are forms of *reinforcement learning* (RL): the model writes responses, each response gets a score called a *reward* (by human or by another model), and post-training makes high-reward responses more likely.

Post-training is also within reach. Pretraining a large model takes thousands of GPUs running for months, which makes it extremely expensive. Post-training starts from a model that already exists, many of them with open weights, and needs far less data: from a few thousand examples to a few million, instead of trillions of tokens. Frontier labs now spend a great deal of compute on post-training too, but every idea it uses can be learned, and tried, with a small model on a single GPU or a laptop.

## What this site does

This site explains post-training techniques from simple to complex, so that a reader can follow, and understand, every piece of this technology. Each page builds on pieces already explained. Every concept is defined before it is used, with examples small enough to check by hand and short code you can run.