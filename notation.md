---
layout: "section"
lang: "en"
title: "Notation"
slug: "notation"
permalink: "/notation"
---

The symbols used on this site, with where each is defined. The same letters mean the same things on every page.

## Text and the model

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\mathcal V$$ | the vocabulary: the fixed set of tokens; $$\vert\mathcal V\vert$$ is its size | [Tokens](tokens#tokens-and-the-vocabulary) |
| $$s_0$$ | the prompt, as a sequence of tokens | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$a_t$$ | the token the model writes at step $$t$$ (an *action*) | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$s_t$$ | the *state* at step $$t$$: the prompt and the tokens written so far, $$s_t=(s_0,a_0,\dots,a_{t-1})$$ | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\bm a$$ | a whole response, $$\bm a=(a_0,\dots,a_{T-1})$$, ending with the end-of-sequence token | [The next-token model](next-token#the-probability-of-a-whole-response) |
| $$T$$ | the length of a response, in tokens | [The next-token model](next-token#the-probability-of-a-whole-response) |
| $$\theta$$ | the model's weights | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$z$$ | the *logits*: one number per vocabulary token, output by the model for the next position | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\pit(a_t\given s_t)$$ | the probability that the model with weights $$\theta$$ writes $$a_t$$ after $$s_t$$; the softmax of $$z$$ | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\pit(\cdot\given s_t)$$ | the whole next-token distribution at $$s_t$$ (the *policy* at that state) | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\pit(\bm a\given s_0)$$ | the probability of a whole response: the product of its token probabilities | [The next-token model](next-token#eq:seq-prob) |
| $$e_a$$ | the one-hot vector of token $$a$$: $$1$$ at $$a$$, $$0$$ elsewhere | [Supervised fine-tuning](sft#the-gradient) |

## Other policies

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\pi_{\text{ref}}$$ | a fixed *reference* model, usually the starting point of training | [Cross-entropy, entropy and KL](entropy-kl#kl-between-two-models-token-by-token) |
| $$\pi_D$$ | the *demonstrator*: the policy that wrote the training responses | [Supervised fine-tuning](sft#what-sft-learns-the-demonstrator) |
| $$\pi_{\text{SFT}}$$ | the model after supervised fine-tuning | [Supervised fine-tuning](sft#what-sft-learns-the-demonstrator) |

## Sampling

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\kappa$$ | the sampling *temperature*: the logits are divided by $$\kappa$$ before the softmax | [Sampling a response](sampling#decoding-settings-change-the-distribution) |
| $$k$$, $$p$$ | top-$$k$$ keeps the $$k$$ most likely tokens; top-$$p$$ keeps the smallest set whose probabilities add up to $$p$$ | [Sampling a response](sampling#decoding-settings-change-the-distribution) |

## Probability and information

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\E[f(X)]$$ | the expectation (average) of $$f(X)$$; $$\E_{\bm a\sim\pit}$$ averages over responses sampled from $$\pit$$ | [Monte Carlo estimates](monte-carlo#the-expectation-of-a-function) |
| $$\Var(X)$$ | the variance of $$X$$; $$\sigma$$ is its square root, the standard deviation | [Monte Carlo estimates](monte-carlo#the-law-of-large-numbers) |
| $$\mu,\ \hat\mu$$ | a true value, and an estimate of it from samples | [Bias and variance](bias-variance#estimators) |
| $$\mathrm{MSE}(\hat\mu)$$ | the mean squared error of an estimate: squared bias plus variance | [Bias and variance](bias-variance#bias-variance-and-the-error) |
| $$n$$ | the number of samples in an estimate | [Monte Carlo estimates](monte-carlo#the-law-of-large-numbers) |
| $$H(p)$$ | the entropy of distribution $$p$$: how spread out it is | [Cross-entropy, entropy and KL](entropy-kl#three-quantities) |
| $$\mathrm{CE}(p,q)$$ | the cross-entropy of $$q$$ on data from $$p$$ | [Cross-entropy, entropy and KL](entropy-kl#three-quantities) |
| $$\KL(p\,\Vert\,q)$$ | the KL divergence from $$p$$ to $$q$$: how different they are; not symmetric | [Cross-entropy, entropy and KL](entropy-kl#three-quantities) |
| $$\grad$$ | the gradient with respect to the weights $$\theta$$ | [Monte Carlo estimates](monte-carlo#from-samples-to-a-gradient-the-log-derivative-trick) |

## Training

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\mathcal D$$ | a dataset of (prompt, response) pairs | [Supervised fine-tuning](sft#the-loss) |
| $$\mathcal L(\theta)$$ | a loss to minimize; $$\mathcal L_{\text{SFT}}$$ is the SFT loss | [Supervised fine-tuning](sft#the-loss) |
| $$R(s_0,\bm a)$$ | the reward of response $$\bm a$$ to prompt $$s_0$$: a score from a checker, a person or a learned model | [What post-training is for](goals) |
| $$J(\pi)$$ | a policy's expected reward, averaged over prompts and its responses | [Supervised fine-tuning](sft#prop:sft-ceiling) |

Logarithms are natural logarithms, so entropy, cross-entropy and KL are in nats. Later chapters add a few symbols, such as $$\tau$$ for a *trajectory* (the states, actions and rewards of one episode). Each letter has one meaning: $$T$$ is always a length, $$\tau$$ a trajectory and $$\kappa$$ a temperature.
