---
layout: "section"
lang: "en"
title: "Sampling a response"
slug: "sampling"
permalink: "/sampling"
---

## Autoregressive sampling

A language model writes a response one token at a time, and each new token is fed back as input for the next. This is what *autoregressive* means.

The simplest version, *plain sampling*, draws every token directly from the model’s own distribution $$\pit$$. It is the basis for everything else, but many applications adjust the distribution before drawing, as described in [Decoding settings change the distribution](#decoding-settings-change-the-distribution) below. Plain sampling is the following loop:

1.  Start from the prompt, $$s_0$$.

2.  Run the model on the current text $$s_t$$ to get the logits, and the probabilities $$\pit(\cdot\given s_t)$$ by [the softmax](next-token#eq:softmax).

3.  Draw one token $$a_t$$ from that distribution.

4.  Append it: $$s_{t+1}=(s_t,a_t)$$.

5.  Stop if $$a_t$$ is the end-of-turn token or the response has reached a maximum length; otherwise go back to step 2.

In code:

```python
# P: prompt length, N: current length, V: vocabulary size
@torch.no_grad()                                          # no gradients when sampling
def sample_response(model, prompt_ids, end_id, max_new_tokens):
    ids = prompt_ids                                      # (P,)
    for _ in range(max_new_tokens):
        logits = model(ids.unsqueeze(0)).logits[0, -1]    # (V,)  next-token logits
        probs = torch.softmax(logits, dim=-1)             # (V,)
        next_id = torch.multinomial(probs, 1)             # (1,)
        ids = torch.cat([ids, next_id])                   # (N+1,)
        if next_id.item() == end_id:
            break
    return ids[len(prompt_ids):]                          # response tokens only
```

The function returns only the response tokens. Drawn this way, a response has exactly [the sequence probability](next-token#eq:seq-prob), whose logarithm is what [`compute_response_logp`](next-token#estimate-response-log-probability-from-one-forward-pass) computes. Real systems avoid recomputing the whole prefix at every step by caching each layer’s keys and values (the *KV cache*), and generate many responses at once.

## Decoding settings change the distribution

Real applications do not always use plain sampling. Over a long response, even rare bad tokens are likely to be drawn now and then, and different tasks call for more or less variety. So step 3 often draws from a modified version of $$\pit(\cdot\given s_t)$$. Three settings are common:

-   **Temperature** $$\kappa>0$$ divides the logits before the softmax: $$\mathrm{softmax}(z/\kappa)$$. $$\kappa<1$$ sharpens the distribution toward the most likely token; $$\kappa>1$$ flattens it. $$\kappa\to0$$ is *greedy decoding*: always take the most likely token.

-   **Top-$$k$$** keeps only the $$k$$ most likely tokens and renormalizes.

-   **Top-$$p$$** (nucleus sampling) keeps the smallest set of most likely tokens whose probabilities add up to at least $$p$$, and renormalizes.

<div class="example" markdown="1">

**Example: temperature and top-$$p$$ on three tokens**

Take logits $$z=(2,1,0)$$ for three candidate tokens.

| setting                                   |    sampling distribution    |
|:------------------------------------------|:---------------------------:|
| $$\kappa=1$$ (the model’s own distribution) | $$(0.665,\ 0.245,\ 0.090)$$ |
| $$\kappa=0.5$$                              | $$(0.867,\ 0.117,\ 0.016)$$ |
| $$\kappa=2$$                                | $$(0.506,\ 0.307,\ 0.186)$$ |
| $$\kappa=1$$, top-$$p$$ with $$p=0.9$$      |   $$(0.731,\ 0.269,\ 0)$$   |
| greedy ($$\kappa\to0$$)                     |       $$(1,\ 0,\ 0)$$       |

For top-$$p$$: the two most likely tokens already cover $$0.665+0.245=0.91\ge0.9$$, so the third is dropped and the remaining two are divided by $$0.91$$.

</div>

{% include practice.html notebook="rejection_sampling" exercise="1" functions="apply_temperature" %}

<details markdown="1">
<summary>Show code</summary>

```python
def compute_sampling_probs(z, temperature=1.0, top_k=None, top_p=None):
    z = z / temperature                        # temperature > 0
    p = np.exp(z - z.max())
    p /= p.sum()                               # softmax
    order = np.argsort(-p)                     # most likely first
    if top_k is not None:
        p[order[top_k:]] = 0                   # keep the k most likely
        p /= p.sum()
    if top_p is not None:
        before = np.cumsum(p[order]) - p[order]
        p[order[before >= top_p]] = 0          # smallest set >= top_p
        p /= p.sum()
    return p

z = np.array([2.0, 1.0, 0.0])                  # logits
np.set_printoptions(precision=3, suppress=True)
print("temperature=1.0:", compute_sampling_probs(z))
print("temperature=0.5:", compute_sampling_probs(z, temperature=0.5))
print("temperature=2.0:", compute_sampling_probs(z, temperature=2.0))
print("top_p=0.9:      ", compute_sampling_probs(z, top_p=0.9))
print("top_k=1:        ", compute_sampling_probs(z, top_k=1))
```

*Output:*

```
temperature=1.0: [0.665 0.245 0.09 ]
temperature=0.5: [0.867 0.117 0.016]
temperature=2.0: [0.506 0.307 0.186]
top_p=0.9:       [0.731 0.269 0.   ]
top_k=1:         [1. 0. 0.]
```

</details>

## Greedy decoding versus sampling

Greedy decoding takes the most likely token at every step. This gives a repeatable answer, though not necessarily the most likely response as a whole. It suits tasks where consistency matters more than variety, such as evaluation on single-answer questions or extracting fields from a document. Chat assistants usually sample instead, which is why the same prompt can get different responses.

For learning, greedy decoding is useless, for two reasons:

-   **No variety, no signal.** Methods that learn from the model’s own attempts compare several of them, keeping the good ones or pushing the better ones up. Greedy decoding returns the same response every time: if it passes, every attempt passes; if it fails, every attempt fails. There is nothing to compare.

-   **No exploration.** A better answer that the model gives with probability $$0.3$$ is never produced greedily, so it can never be reinforced.

So when a model generates responses for its own training, the default is plain sampling: temperature $$1$$, with no top-$$k$$ or top-$$p$$. The responses then come from $$\pit$$ itself, the same distribution whose log-probabilities the training loss uses. [Rejection sampling](rejection-sampling#sample-at-temperature-1) shows what goes wrong otherwise.

How much variety sampling can produce is measured by the *entropy* of the next-token distribution ([Entropy, cross-entropy, and KL](entropy-kl#definitions)). Entropy is high when the probability is spread over many tokens, and close to zero when almost all of it sits on one token. It is worth monitoring during training: if it drops close to zero, sampling behaves almost like greedy decoding, the attempts look alike, and learning stalls. [Exploration in Policy Gradient](exploration#entropy-collapse), in a later chapter, shows how this happens.
