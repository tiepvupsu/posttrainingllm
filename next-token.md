---
layout: "section"
lang: "en"
title: "The next-token model"
slug: "next-token"
permalink: "/next-token"
---

Post-training changes the probabilities a model gives to its next token. This page names those probabilities, shows how they combine into the probability of a whole response, and how to compute it.

## Logits, softmax and the policy

Suppose that the input to the model is the prefix $$s_t$$: the prompt $$s_0$$ followed by the tokens $$a_0,\dots,a_{t-1}$$ generated so far. Its last layer outputs the *logits* vector $$z\in\mathbb R^{\vert \mathcal V\vert }$$, with one element for each token in the vocabulary. The softmax function turns the logits into the probability of each next token:

$$
\pit(a\given s_t)=\frac{e^{z_a}}{\sum_{b\in\mathcal V}e^{z_b}},\qquad a\in\mathcal V, \label{eq:softmax}
$$

where $$\theta$$ are the model’s weights.

In the language of *reinforcement learning* this is a *policy*: a rule that maps a *state* to a distribution over *actions*.

* The **state** $$s_t$$ is everything the model has seen: the prompt and the tokens it has written so far.

* The **action** $$a_t$$ is the next token, one of $$\vert \mathcal V\vert $$ choices.

* The **transition** is trivial: writing $$a_t$$ makes the next state $$s_{t+1}=(s_t,a_t)$$.

So $$\pit(a_t\given s_t)$$ reads “the probability that the model with weights $$\theta$$ writes token $$a_t$$ after the text $$s_t$$.” Post-training changes the weights $$\theta$$, and with them these probabilities.

## The probability of a whole response

A response is a sequence $$\bm a=(a_0,\dots,a_{T-1})$$, ending with the end-of-turn token. By the chain rule of probability, its probability given the prompt is the product of the next-token probabilities, and its log-probability is the sum of their logs:

$$
\begin{aligned}
\pit(\bm a\given s_0)&=\prod_{t=0}^{T-1}\pit(a_t\given s_t),\\
\log\pit(\bm a\given s_0)&=\sum_{t=0}^{T-1}\log\pit(a_t\given s_t).
\end{aligned} \label{eq:seq-prob}
$$

In practice the log form is used: a product of many probabilities below one quickly underflows to zero in floating point, while a sum of their logs does not.

<div class="example" markdown="1">

**Example: the probability of answer A**

For the discount prompt of [Special tokens and the chat template](tokens#sec:chat-template) (“A shirt costs $20 after a 20% discount. What was the original price?”), suppose the answer “$25” is written as the three tokens “`$`,” “`25`,” “`<|end|>`.” If the model gives probability $$0.9$$ to “`$`” after the prompt, $$0.6$$ to “`25`” after “`$`,” and $$0.95$$ to “`<|end|>`” after “`$25`,” then

$$
\begin{aligned}
\pit(\bm a\given s_0)&=0.9\times0.6\times0.95=0.513,\\
\log\pit(\bm a\given s_0)&=-0.105-0.511-0.051=-0.667.
\end{aligned}
$$

The second step is where the answer is decided: the remaining $$0.4$$ after “`$`” goes to “`24`,” “`16`” and other tokens. The probability that the model answers $25 at all is the total probability of *every* token sequence that gives that answer; this one is the most likely of them.

</div>
<div class="example" id="running-example" markdown="1">

**Example: the running example**

The rest of this site uses the discount prompt as its *running example*. To keep the numbers small, it groups every response into one of three answers:

-   **A**: “$25, since $$20/0.8=25$$.” Correct.

-   **B**: “$24. Add 20% back: $$20\times1.2=24$$.” Wrong, but confident and plausible.

-   **C**: “$16, since $$20\times0.8=16$$.” Wrong.

A policy is then just three probabilities that sum to $$1$$, written as a vector $$\big(\pit(A),\pit(B),\pit(C)\big)$$. Our model gives $$(0.5,0.3,0.2)$$: asked this question many times, it answers A half the time, B $$30\%$$ of the time and C $$20\%$$ of the time, so its accuracy is $$0.5$$. Each answer’s probability is the total of [the sequence probability](#eq:seq-prob) over all the ways of writing it, so this is still the real model’s distribution, only with billions of sequences grouped into three buckets. Every formula on this site (cross-entropy and KL in this chapter, the policy gradient and others in later chapters) applies to it as it does to the full model, and each computation fits on one line.

</div>

## Estimate response log-probability from one forward pass

Computing [](#eq:seq-prob) for a response that already exists takes only one forward pass, although the response was written one token at a time. All its tokens are known, and the causal mask of a transformer lets each position see only the tokens before it, so a single pass over prompt and response gives the next-token distribution at every position at once. Scoring known tokens this way is called *teacher forcing*.

{% include practice.html notebook="sft" exercise="3" functions="token_logprobs" %}

<details markdown="1">
<summary>Show code</summary>

```python
# P: prompt length, T: response length, N = P + T, V: vocabulary size
def compute_response_logp(model, prompt_ids, response_ids):
    ids = torch.cat([prompt_ids, response_ids])      # (N,)

    batch = ids.unsqueeze(0)                         # (1, N)  batch of one
    logits = model(batch).logits                     # (1, N, V)
    logits = logits[0, :-1]                          # (N-1, V)
    targets = ids[1:]                                # (N-1,)  logits[t] predicts targets[t]

    logp = logits.log_softmax(dim=-1)                # (N-1, V)
    positions = torch.arange(len(targets))           # (N-1,)
    tok_logp = logp[positions, targets]              # (N-1,)  log-prob of each actual token

    mask = torch.zeros_like(tok_logp)                # (N-1,)
    mask[len(prompt_ids) - 1:] = 1                   # 1 on the T response tokens
    return (tok_logp * mask).sum()                   # scalar, eq. (seq-prob)
```

</details>

The *mask* keeps only the response tokens: the prompt was given, not written by the model, so its tokens are not actions. The same mask appears in every loss on this site, from [supervised fine-tuning](sft) to the RL methods discussed in later chapters. Note the shift by one: the logits at position $$t$$ predict token $$t+1$$, a frequent source of off-by-one bugs.
