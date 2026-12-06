---
layout: "section"
lang: "en"
title: "The next-token model: what πθ(aₜ | sₜ) means"
slug: "next-token"
permalink: "/next-token"
---

Text is now a sequence of token IDs. A language model turns any prefix of that sequence into a probability for each possible next token.

## Logits, softmax and the policy

Feed the model a prefix $$s_t$$: the prompt $$s_0$$ followed by the tokens $$a_0,\dots,a_{t-1}$$ generated so far. Its last layer outputs one number per vocabulary entry, the *logits* $$z\in\mathbb R^{\vert \mathcal V\vert }$$. A softmax turns them into probabilities:

$$
\pit(a\given s_t)=\frac{e^{z_a}}{\sum_{b\in\mathcal V}e^{z_b}},\qquad a\in\mathcal V, \label{eq:softmax}
$$

where $$\theta$$ are the model’s weights. In the language of reinforcement learning this is a *policy*: a rule that maps a *state* to a distribution over *actions*.

-   The **state** $$s_t$$ is everything the model has seen: the prompt and the tokens it has written so far.

-   The **action** $$a_t$$ is the next token, one of $$\vert \mathcal V\vert $$ choices.

-   The **transition** is trivial: writing $$a_t$$ makes the next state $$s_{t+1}=(s_t,a_t)$$.

So $$\pit(a_t\given s_t)$$ reads “the probability that the model with weights $$\theta$$ writes token $$a_t$$ after the text $$s_t$$.” Post-training changes $$\theta$$, and with it these probabilities; it never changes the vocabulary or the way text is produced. A later chapter builds the general framework of states and actions; for now the token picture is enough.

## The probability of a whole response

A response is a sequence $$\bm a=(a_0,\dots,a_{T-1})$$, ending with the end-of-turn token. By the chain rule of probability, its probability given the prompt is the product of the next-token probabilities, and its log-probability is the sum of their logs:

$$
\begin{aligned}
\pit(\bm a\given s_0)&=\prod_{t=0}^{T-1}\pit(a_t\given s_t),\\
\log\pit(\bm a\given s_0)&=\sum_{t=0}^{T-1}\log\pit(a_t\given s_t).
\end{aligned} \label{eq:seq-prob}
$$

No approximation is involved; this is the definition of conditional probability, and it is why the model only ever needs to predict one token at a time. The log form is the one used in practice: products of thousands of numbers below $$1$$ underflow, and sums do not.

<div class="workedexample" markdown="1">

**Worked example: the probability of answer A**

For the discount prompt of [Special tokens and the chat template](tokens#sec:chat-template), suppose the answer “$25” is written as the three tokens “`$`,” “`25`,” “`<|end|>`.” If the model gives probability $$0.9$$ to “`$`” after the prompt, $$0.6$$ to “`25`” after “`$`,” and $$0.95$$ to “`<|end|>`” after “`$25`,” then

$$
\begin{aligned}
\pit(\bm a\given s_0)&=0.9\times0.6\times0.95=0.513,\\
\log\pit(\bm a\given s_0)&=-0.105-0.511-0.051=-0.667.
\end{aligned}
$$

The second step is where the answer is decided: the remaining $$0.4$$ after “`$`” goes to “`24`,” “`16`” and other tokens. The probability that the model answers $25 at all is the total probability of *every* token sequence that gives that answer; this one is the most likely of them. From [Post-Training and Supervised Fine-Tuning](landscape#ch:landscape) on, the running example groups all responses into three answers, A ($25, correct), B ($24) and C ($16), and starts with the model at $$\pit=(0.5,0.3,0.2)$$ over them.

</div>

## Every log-probability from one forward pass

Computing [](#eq:seq-prob) for a response we already have does not require generating it again. A transformer processes all positions of a sequence in parallel, and its causal mask makes position $$t$$ see only the tokens before it. One forward pass over prompt and response together therefore gives the logits for every position, and from them the log-probability of the token that actually comes next. Feeding the true previous tokens rather than the model’s own guesses is called *teacher forcing*.

```
ids = torch.cat([prompt_ids, response_ids])    # one sequence
logits = model(ids[None]).logits[0, :-1]       # predicts ids[1:]
logp = logits.log_softmax(-1)
tok_logp = logp.gather(-1, ids[1:, None])[:, 0]
mask = torch.zeros_like(tok_logp)
mask[len(prompt_ids) - 1:] = 1                 # response tokens only
seq_logp = (tok_logp * mask).sum()             # eq. (seq-prob)
```

The *mask* keeps only the response tokens: the prompt was given, not written by the model, so its tokens are not actions. The same mask appears in every loss on this site, from supervised fine-tuning ([Supervised fine-tuning (SFT)](sft#sec:sft)) to tool-using agents. Note the shift by one: the logits at position $$t$$ predict token $$t+1$$, a frequent source of off-by-one bugs.

<div class="keyidea" markdown="1">

**Key idea**

A language model is a policy: the state is the text so far, the action is the next token, and $$\pit(a_t\given s_t)$$ is a softmax over the vocabulary. A response’s log-probability is the sum of its tokens’ log-probabilities, and one forward pass with teacher forcing gives all of them; a mask selects the tokens the model wrote.

</div>
