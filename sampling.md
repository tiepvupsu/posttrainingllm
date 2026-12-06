---
layout: "section"
lang: "en"
title: "Sampling a response"
slug: "sampling"
permalink: "/sampling"
---

The model gives a distribution over the next token. Generating text means drawing from it, one token at a time, and the way we draw changes which distribution the text comes from.

## Autoregressive sampling

A response is produced by a loop:

1.  Start from the prompt, $$s_0$$.

2.  Run the model on the current text $$s_t$$ to get the logits, and the probabilities $$\pit(\cdot\given s_t)$$ by [equation (1) in the next-token model](next-token#eq:softmax).

3.  Draw one token $$a_t$$ from that distribution.

4.  Append it: $$s_{t+1}=(s_t,a_t)$$.

5.  Stop if $$a_t$$ is the end-of-turn token or the response has reached a maximum length; otherwise go back to step 2.

In code:

```
ids = prompt_ids
for t in range(max_new_tokens):
    logits = model(ids).logits[-1]      # next-token logits
    probs = torch.softmax(logits, dim=-1)
    next_id = torch.multinomial(probs, 1)
    ids = torch.cat([ids, next_id])
    if next_id == end_id:
        break
```

Drawn this way, a response has exactly the probability [equation (2) in the next-token model](next-token#eq:seq-prob). Real systems avoid recomputing the whole prefix at every step by caching each layer’s keys and values (the *KV cache*), and generate many responses at once.

## Decoding settings change the distribution

Step 3 rarely samples from $$\pit(\cdot\given s_t)$$ exactly as the model outputs it. Three settings are common:

-   **Temperature** $$\tau>0$$ divides the logits before the softmax: $$\mathrm{softmax}(z/\tau)$$. $$\tau<1$$ sharpens the distribution toward the most likely token; $$\tau>1$$ flattens it. $$\tau\to0$$ is *greedy decoding*: always take the most likely token.

-   **Top-$$k$$** keeps only the $$k$$ most likely tokens and renormalizes.

-   **Top-$$p$$** (nucleus sampling) keeps the smallest set of most likely tokens whose probabilities add up to at least $$p$$, and renormalizes.

<div class="workedexample" markdown="1">

**Worked example: temperature and top-$$p$$ on three tokens**

Take logits $$z=(2,1,0)$$ for three candidate tokens.

| setting                                   |    sampling distribution    |
|:------------------------------------------|:---------------------------:|
| $$\tau=1$$ (the model’s own distribution) | $$(0.665,\ 0.245,\ 0.090)$$ |
| $$\tau=0.5$$                              | $$(0.867,\ 0.117,\ 0.016)$$ |
| $$\tau=2$$                                | $$(0.506,\ 0.307,\ 0.186)$$ |
| $$\tau=1$$, top-$$p$$ with $$p=0.9$$      |   $$(0.731,\ 0.269,\ 0)$$   |
| greedy ($$\tau\to0$$)                     |       $$(1,\ 0,\ 0)$$       |

For top-$$p$$: the two most likely tokens already cover $$0.665+0.245=0.91\ge0.9$$, so the third is dropped and the remaining two are divided by $$0.91$$.

</div>

*In code:*

```
softmax = lambda z: np.exp(z) / np.exp(z).sum()
z = np.array([2.0, 1.0, 0.0])          # logits
for tau in [1.0, 0.5, 2.0]:
    print(f"tau={tau}:", softmax(z / tau))
p = softmax(z)                          # top-p, p = 0.9
keep = np.cumsum(p) - p < 0.9           # smallest set >= 0.9
print("top-p:  ", np.where(keep, p, 0) / p[keep].sum())
```

*Output:*

```
tau=1.0: [0.665 0.245 0.09 ]
tau=0.5: [0.867 0.117 0.016]
tau=2.0: [0.506 0.307 0.186]
top-p:   [0.731 0.269 0.   ]
```

## Greedy decoding versus sampling

Greedy decoding gives the single most likely continuation, which is often what we want when answering a user. For learning it is useless, for two reasons:

-   **No variety, no signal.** Methods that learn from the model’s own attempts compare several of them, keeping the good ones or pushing the better ones up. Greedy decoding returns the same response every time: if it passes, every attempt passes; if it fails, every attempt fails. There is nothing to compare.

-   **No exploration.** A better answer that the model gives with probability $$0.3$$ is never produced greedily, so it can never be reinforced.

The spread of the next-token distributions is measured by the policy’s *entropy* ([Cross-entropy, entropy and KL](entropy-kl#sec:info-basics)). It is watched during training: if it collapses, sampling becomes nearly greedy and learning stalls.

## Which settings, when

The right settings depend on what the samples are for.

| use                                                             | settings, and why                                                                                                                                                                                                    |
|:----------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RL training (policy gradient, PPO, GRPO)                        | $$\tau=1$$, no top-$$k$$ or top-$$p$$. The update treats each sample as drawn from $$\pit$$, the distribution whose log-probabilities appear in the loss. A tempered or truncated sample comes from a different one. |
| building data (rejection sampling, best-of-$$N$$, distillation) | Any settings; $$\tau$$ between $$0.7$$ and $$1$$ with top-$$p$$ around $$0.95$$ is common. The samples are filtered and then used as training targets, so no gradient assumes where they came from.                  |
| evaluation                                                      | Greedy for single-answer accuracy, or the model’s recommended $$\tau$$ and top-$$p$$ when several samples are scored (pass@$$k$$, *pass@1 versus pass@$$k$$*).                                                       |

If an RL run must sample at $$\tau\ne1$$, for instance slightly above $$1$$ to explore more, the trainer must compute log-probabilities from the same tempered distribution, $$\mathrm{softmax}(z/\tau)$$, or the probabilities in the loss no longer match the sampler. Truncation is harder to correct: a token outside the top-$$p$$ set has probability $$0$$ under the sampler and cannot be reweighted, so most recipes simply do not truncate. Frameworks for RL on language models handle both by default; it is still worth checking.

<div class="keyidea" markdown="1">

**Key idea**

A response is drawn one token at a time from $$\pit(\cdot\given s_t)$$. Temperature, top-$$k$$ and top-$$p$$ change that distribution. RL training samples at $$\tau=1$$ without truncation, because its updates assume the samples come from $$\pit$$ itself; data generation and evaluation can use any settings.

</div>
