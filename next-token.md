---
layout: "section"
lang: "en"
title: "The next-token model"
slug: "next-token"
permalink: "/next-token"
---

## Logits, softmax and the policy

Suppose that the input to the model is prefix $$s_t$$: the prompt $$s_0$$ followed by the tokens $$a_0,\dots,a_{t-1}$$ generated so far. Its last layer outputs the *logits* vector $$z\in\mathbb R^{\vert \mathcal V\vert }$$, with each element being associated to a token in the vocabulary. The probabilities of each next token is determined by the softmax function:

$$
\pit(a\given s_t)=\frac{e^{z_a}}{\sum_{b\in\mathcal V}e^{z_b}},\qquad a\in\mathcal V, \label{eq:softmax}
$$

where $$\theta$$ are the model’s weights.

In the language of *reinforcement learning* this is a *policy*: a rule that maps a *state* to a distribution over *actions*.

* The **state** $$s_t$$ is everything the model has seen: the prompt and the tokens it has written so far.

* The **action** $$a_t$$ is the next token, one of $$\vert \mathcal V\vert $$ choices.

* The **transition** is trivial: writing $$a_t$$ makes the next state $$s_{t+1}=(s_t,a_t)$$.

So $$\pit(a_t\given s_t)$$ reads “the probability that the model with weights $$\theta$$ writes token $$a_t$$ after the text $$s_t$$.” Post-training process will changes the model weight $$\theta$$, and with it these probabilities.

## The probability of a whole response

A response is a sequence $$\bm a=(a_0,\dots,a_{T-1})$$, ending with the end-of-turn token. By the chain rule of probability, its probability given the prompt is the product of the next-token probabilities, and its log-probability is the sum of their logs:

$$
\begin{aligned}
\pit(\bm a\given s_0)&=\prod_{t=0}^{T-1}\pit(a_t\given s_t),\\
\log\pit(\bm a\given s_0)&=\sum_{t=0}^{T-1}\log\pit(a_t\given s_t).
\end{aligned} \label{eq:seq-prob}
$$

The log form is the one used in practice to avoid underflow when multiplying multiple small numbers.

<div class="example" markdown="1">

**Example: the probability of answer A**

For the discount prompt of [Special tokens and the chat template](tokens#sec:chat-template) (“A shirt costs $20 after a 20% discount. What was the original price?”), suppose the answer “$25” is written as the three tokens “`$`,” “`25`,” “`<|end|>`.” If the model gives probability $$0.9$$ to “`$`” after the prompt, $$0.6$$ to “`25`” after “`$`,” and $$0.95$$ to “`<|end|>`” after “`$25`,” then

$$
\begin{aligned}
\pit(\bm a\given s_0)&=0.9\times0.6\times0.95=0.513,\\
\log\pit(\bm a\given s_0)&=-0.105-0.511-0.051=-0.667.
\end{aligned}
$$

The second step is where the answer is decided: the remaining $$0.4$$ after “`$`” goes to “`24`,” “`16`” and other tokens. The probability that the model answers $25 at all is the total probability of *every* token sequence that gives that answer; this one is the most likely of them. For demonstration purpose, from [Post-Training and Supervised Fine-Tuning](landscape#ch:landscape) on, the running example groups all responses into three answers, A ($25, correct), B ($24) and C ($16), and starts with the model at $$\pit=(0.5,0.3,0.2)$$ probabilities over them.

</div>

## Estimate response log-probability from one forward pass

Computing [](#eq:seq-prob) for a response requires only one forward pass over a batch.

```python
# P: prompt length, R: response length, T = P + R, V: vocabulary size
def compute_response_logp(model, prompt_ids, response_ids):
    ids = torch.cat([prompt_ids, response_ids])      # (T,)

    batch = ids.unsqueeze(0)                         # (1, T)  batch of one
    logits = model(batch).logits                     # (1, T, V)
    logits = logits[0, :-1]                          # (T-1, V)
    targets = ids[1:]                                # (T-1,)  logits[t] predicts targets[t]

    logp = logits.log_softmax(dim=-1)                # (T-1, V)
    positions = torch.arange(len(targets))           # (T-1,)
    tok_logp = logp[positions, targets]              # (T-1,)  log-prob of each actual token

    mask = torch.zeros_like(tok_logp)                # (T-1,)
    mask[len(prompt_ids) - 1:] = 1                   # 1 on the R response tokens
    return (tok_logp * mask).sum()                   # scalar, eq. (seq-prob)
```

The *mask* keeps only the response tokens: the prompt was given, not written by the model, so its tokens are not actions. The same mask appears in every loss on this site, from supervised fine-tuning ([Supervised fine-tuning (SFT)](sft#sec:sft)) to more advanced methods later. Note the shift by one: the logits at position $$t$$ predict token $$t+1$$, a frequent source of off-by-one bugs.
