---
layout: "section"
lang: "en"
title: "Tokens, templates, and base versus instruct models"
slug: "tokens"
permalink: "/tokens"
---

Before a model can assign a probability to text, the text has to become a sequence of symbols from a fixed set.

## Tokens and the vocabulary

A *tokenizer* splits text into *tokens*, pieces from a fixed vocabulary $$\mathcal V$$ of typically $$30{,}000$$ to $$250{,}000$$ entries. Common words are single tokens; rare words split into several pieces; numbers are often split into digits or small groups. Most tokenizers are built by byte-pair encoding: start from bytes and repeatedly merge the most frequent adjacent pair into a new token, until the vocabulary has the desired size. Each token has an integer ID, and the model only ever sees IDs.

Two consequences matter later. Lengths are counted in tokens, not words: a cap of $$4{,}096$$ tokens is about $$3{,}000$$ English words. And the same text can be split in more than one way, so the token sequence a model produced must be kept as it is; re-tokenizing its text can give a different sequence.

## Special tokens and the chat template {#sec:chat-template}

Besides text pieces, the vocabulary holds *special tokens* that never appear in ordinary text: an end-of-sequence token, markers for the start and end of each speaker’s turn, and sometimes markers for tool calls. A *chat template* is a fixed layout that uses them to turn a conversation into one sequence. Templates differ between model families; a typical one looks like this:

```
<|user|>
A shirt costs $20 after a 20
What was the original price?<|end|>
<|assistant|>
$25, since 20/0.8 = 25.<|end|>
```

Everything up to and including `<|assistant|>` is the prompt; the rest, including the closing `<|end|>`, is the response. The model ends its turn by writing `<|end|>`, so emitting that token is how it decides to stop. At inference the same template is applied to the user’s message and the model continues after `<|assistant|>`. Using a different template at inference than in training is a common source of bad outputs.

## Base and instruct models

A *base* (pretrained) model is trained to predict the next token of documents from the web, books and code. Given the text above without a template, it continues it the way a document would: it may answer, or it may write three more word problems. An *instruct* (chat) model is a base model after post-training. It has learned the template, answers as an assistant, and stops at the end of its turn. This site is about the steps between the two.

<div class="keyidea" markdown="1">

**Key idea**

Models read and write tokens from a fixed vocabulary. A chat template lays out a conversation as one token sequence, with special tokens for roles and for the end of a turn. Post-training turns a base model, which continues documents, into an instruct model, which answers and stops.

</div>
