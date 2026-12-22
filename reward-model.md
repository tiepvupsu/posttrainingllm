---
layout: "section"
lang: "en"
title: "The reward model"
slug: "reward-model"
permalink: "/reward-model"
---

Stage 2 of [the RLHF pipeline](rlhf) turns human comparisons into a reward model $$r_\phi$$. This page builds it from the smallest pieces: the sigmoid, the Bradley–Terry model of pairwise choices, and the loss that fits it.

## What the reward model is

Take a copy of $$\pi_{\text{SFT}}$$ and replace its output layer, which maps the final hidden state to one logit per vocabulary token, with a linear layer that maps it to a single number. Feed it the prompt followed by a complete response, and read that number at the last token: that is $$r_\phi(s_0,\bm a)$$. Its parameters $$\phi$$ are separate from the policy's $$\theta$$. Starting from the SFT model means the reward model already understands the language and the task; training only has to teach it what people prefer.

**The data.** Labelers see a prompt and two responses, usually sampled from $$\pi_{\text{SFT}}$$, and pick the better one. Each label is a triple $$(s_0,\bm a_w,\bm a_l)$$: the prompt, the preferred ("winning") response and the other ("losing") response. To turn such labels into a training signal we need a model of how scores produce choices.

## The sigmoid

Write $$\sigma$$ for the *logistic sigmoid*,

$$
\sigma(x)=\frac{1}{1+e^{-x}}, \label{eq:sigmoid}
$$

which squashes any real number into a probability between $$0$$ and $$1$$: $$\sigma(0)=0.5$$, $$\sigma(1)=0.73$$, $$\sigma(2)=0.88$$, and $$\sigma(-x)=1-\sigma(x)$$. It is the function that turns a score into a probability in logistic regression.

## The Bradley–Terry model

[Bradley and Terry (1952)](#ref-bradley1952) proposed a model for ranking from pairwise contests, such as chess games. Give each item $$i$$ a real *score* $$r_i$$. The probability that $$i$$ beats $$j$$ is

$$
\Pr[i\text{ beats }j]=\frac{e^{r_i}}{e^{r_i}+e^{r_j}}=\sigma(r_i-r_j).
$$

(Divide the numerator and denominator by $$e^{r_i}$$ to get the second form.) Three properties make it useful:

-   **Only differences matter.** Equal scores give a 50/50 contest; a gap of $$1$$ gives $$73\%$$; a gap of $$2$$ gives $$88\%$$. Adding the same constant to every score changes nothing, so scores are defined only up to a shift.
-   **It is logistic regression.** Fitting scores to observed outcomes by maximum likelihood is logistic regression whose input is the score difference.
-   **It is familiar.** Elo ratings in chess are the same model, with scores rescaled so that a 400-point gap means $$10{:}1$$ odds.

<div class="derivation" markdown="1">

**Step by step: where the Bradley–Terry form comes from**

1. **Noisy perception.** Each response has a quality $$r$$. A labeler perceives it with independent noise, $$u=r+\varepsilon$$, and prefers the response with the higher $$u$$.
2. **Gumbel noise.** If $$\varepsilon$$ follows a standard Gumbel distribution, the difference of two independent such noises follows the logistic distribution, whose cumulative distribution function is $$\sigma$$.
3. **The choice probability.** $$\Pr[\bm a_w\succ\bm a_l]=\Pr[\varepsilon_l-\varepsilon_w<r_w-r_l]=\sigma(r_w-r_l)$$.

</div>

## The loss

Treat each response's reward-model output as its Bradley–Terry score:

$$
\Pr[\bm a_w\succ\bm a_l\given s_0]=\sigma\big(r_\phi(s_0,\bm a_w)-r_\phi(s_0,\bm a_l)\big), \label{eq:bt}
$$

and fit $$\phi$$ by maximum likelihood over all labeled pairs, that is, by minimizing

$$
\mathcal L_{\text{RM}}(\phi)=-\E_{(s_0,\bm a_w,\bm a_l)}\Big[\log\sigma\big(r_\phi(s_0,\bm a_w)-r_\phi(s_0,\bm a_l)\big)\Big]. \label{eq:rm-loss}
$$

<div class="derivation" markdown="1">

**Step by step: the gradient of the reward-model loss**

1. **One comparison.** Write $$\Delta=r_\phi(s_0,\bm a_w)-r_\phi(s_0,\bm a_l)$$, the *margin*. The loss is $$\ell=-\log\sigma(\Delta)$$.
2. **Derivative of $$\log\sigma$$.** $$\frac{d}{dx}\log\sigma(x)=1-\sigma(x)$$, so $$\frac{d\ell}{d\Delta}=-(1-\sigma(\Delta))$$.
3. **Chain rule.** $$\nabla_\phi\ell=-\big(1-\sigma(\Delta)\big)\big(\nabla_\phi r_\phi(s_0,\bm a_w)-\nabla_\phi r_\phi(s_0,\bm a_l)\big)$$.

Gradient descent raises the winner's score and lowers the loser's, weighted by $$1-\sigma(\Delta)$$: how wrong the model currently is.

</div>

<div class="example" markdown="1">

**Example: a reward model for the discount prompt**

Labelers usually prefer A to B and B to C. A reward model that scores $$r_\phi=(2,1,0)$$ predicts $$\Pr[A\succ B]=\sigma(1)=0.73$$, $$\Pr[B\succ C]=0.73$$ and $$\Pr[A\succ C]=\sigma(2)=0.88$$. Only differences matter: $$(12,11,10)$$ would predict the same.

For one observed comparison "A over B", the loss is $$-\log0.73=0.31$$ and the gradient weight is $$1-0.73=0.27$$. If the model had instead scored B one point above A, the loss would be $$1.31$$ and the weight $$0.73$$: wrong, confident predictions get the largest updates, as in logistic regression.

</div>

*In code:*

```python
sigmoid = lambda x: 1 / (1 + np.exp(-x))
r = {"A": 2.0, "B": 1.0, "C": 0.0}     # reward-model scores
for w, l in [("A", "B"), ("B", "C"), ("A", "C")]:
    print(f"P({w} > {l}) = {sigmoid(r[w] - r[l]):.2f}")
for d in [1.0, -1.0]:      # score margin r(A) - r(B)
    p = sigmoid(d)         # label: A preferred
    loss, weight = -np.log(p), 1 - p
    print(f"margin {d:+.0f}: loss={loss:.2f} w={weight:.2f}")
```

*Output:*

```
P(A > B) = 0.73
P(B > C) = 0.73
P(A > C) = 0.88
margin +1: loss=0.31 w=0.27
margin -1: loss=1.31 w=0.73
```

## Which weights are trained

The new one-number head starts from random values, but it is not the only thing trained. The usual practice, followed by InstructGPT and Llama 2 ([Ouyang and others 2022](#ref-ouyang2022); [Touvron and others 2023](#ref-touvron2023)), is to train the whole network on [](#eq:rm-loss).

Why not train only the head? With a frozen backbone the reward is a linear function of fixed features, $$r_\phi=w^\top h(s_0,\bm a)$$, where $$h$$ is the SFT model's last hidden state: a *linear probe*. Those features were learned for predicting the next token, not for judging whether an answer is correct or helpful, and a linear probe on them gives a noticeably weaker reward model, which the policy can fool more easily. The options, from best to cheapest:

-   **Whole network and head**: the standard choice.
-   **LoRA adapters and head**: close in quality at a fraction of the memory ([What SFT trains](sft#sec:sft-weights)).
-   **Top layers and head**: a middle ground.
-   **Head only**: a cheap baseline; expect a weaker reward model.

The data is small (tens to hundreds of thousands of comparisons) relative to the model, so the learning rate is small, around $$10^{-6}$$ to $$10^{-5}$$, and training usually runs for about one epoch. Reward models overfit quickly, and an overfit reward model is confidently wrong on the new responses the policy will produce.

## Freezing, and refreshing in rounds

After training, the reward model is frozen: during RL it only scores the policy's samples. Training it on the policy's own outputs, without new human labels, would let the two drift together: the policy would learn whatever the reward model likes, the reward model would learn to like whatever the policy writes, and the score would stop meaning anything.

Freezing has its own cost. The reward model was trained on responses from $$\pi_{\text{SFT}}$$, and as the policy improves it writes responses the reward model has never seen, where its scores are least reliable. The fix is to work in *rounds*: run RL for a while, collect fresh human comparisons on the current policy's outputs, retrain the reward model on all comparisons so far, and run RL again. Llama 2 used about five such rounds ([Touvron and others 2023](#ref-touvron2023)).

<div class="keyidea" markdown="1">

**Key idea**

A reward model is the SFT network with a one-number head, trained by logistic regression on score differences: $$-\log\sigma(r_\phi(\bm a_w)-r_\phi(\bm a_l))$$. Only differences of its scores mean anything.

</div>

**The vanilla method.** Collect pairs from $$\pi_{\text{SFT}}$$, have people pick the better one, fine-tune a copy of the SFT model with a scalar head on [](#eq:rm-loss) for one epoch, freeze it.

**Its limits.** It is accurate only near the responses it was trained on, and a pairwise score cannot express everything people care about. The next page plugs it into RL and shows what happens where it is wrong.

## References

Bradley, Ralph Allan, and Milton E. Terry. 1952. "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons." *Biometrika* 39 (3/4): 324–45.
{: #ref-bradley1952 .csl-entry}

Ouyang, Long, and others. 2022. "Training Language Models to Follow Instructions with Human Feedback." In *Advances in Neural Information Processing Systems*.
{: #ref-ouyang2022 .csl-entry}

Touvron, Hugo, and others. 2023. "Llama 2: Open Foundation and Fine-Tuned Chat Models." *arXiv Preprint arXiv:2307.09288*.
{: #ref-touvron2023 .csl-entry}
