---
layout: "section"
lang: "en"
title: "Supervised fine-tuning (SFT)"
slug: "sft"
permalink: "/sft"
---

*Supervised fine-tuning* (SFT) uses the first of [the three signals](sft-and-rejection-sampling#three-kinds-of-signal), **demonstrations**: it trains the model on examples of good responses, with the same next-token objective as pretraining. It is usually the first post-training stage, and the model it produces is the starting point for the more advanced methods that follow.

## The data: prompts and responses

An SFT example is a pair: a prompt $$s_0$$ and a good response $$\bm a$$, written by a person or by a stronger model. Before training, the pair is laid out with the model’s chat template ([Special tokens and the chat template](tokens#sec:chat-template)): everything up to the assistant-turn marker is the prompt, and the rest, including the closing end-of-turn token, is the response. Learning to emit that token is how the model learns to stop.

Datasets are small by pretraining standards: from about a thousand carefully written examples, which is already enough to teach format and style ([Zhou and others 2023](#ref-zhou2023lima)), to a few million for broad instruction following. Quality and diversity matter more than quantity.

## The loss function {#the-loss}

SFT minimizes the negative log-likelihood of the responses given their prompts:

$$
\mathcal L_{\text{SFT}}(\theta)=-\E_{(s_0,\bm a)\sim\mathcal D}\Big[\sum_{t=0}^{T-1}\log\pit(a_t\given s_t)\Big],
\qquad s_t=(s_0,a_0,\dots,a_{t-1}). \label{eq:sft}
$$

The loss differs from the pretraining loss only in which tokens count. Prompt tokens are *masked* out, because we want the model to learn to answer, not to write prompts.

<div class="derivation" markdown="1">

**Step by step: where the SFT loss comes from**

**1. Maximum likelihood.** We have pairs (prompt $$s_0$$, good response $$\bm a$$) and want a model under which those responses are likely given their prompts. The standard estimator maximizes the average log-probability of the data, or equivalently minimizes its negative:

$$
\mathcal L_{\text{SFT}}(\theta)=-\E_{(s_0,\bm a)\sim\mathcal D}\big[\log\pit(\bm a\given s_0)\big].
$$

This is the same principle as fitting a logistic regression: choose the parameters that make the observed outcomes most probable.

**2. Split the response into tokens.** By [the sequence probability](next-token#eq:seq-prob),

$$
\log\pit(\bm a\given s_0)=\sum_t\log\pit(a_t\given s_t).
$$

Substituting into step 1 gives [](#eq:sft). Each term $$-\log\pit(a_t\given s_t)$$ is the cross-entropy between the model’s softmax and the one-hot vector of the correct token ([Entropy, cross-entropy, and KL](entropy-kl#definitions)), which is why SFT is often described as “next-token cross-entropy on the response.”

**3. Masking falls out of the conditioning.** We model $$\pit(\bm a\given s_0)$$, not $$\pit(s_0)$$, so the sum runs over response tokens only. In code the model reads prompt and response in [one forward pass](next-token#estimate-response-log-probability-from-one-forward-pass), and the loss at prompt positions is ignored.

</div>
<div class="example" markdown="1">

**Example: a two-token response**

Prompt $$s_0=$$ “`2+2=`,” response $$\bm a=(\texttt{4},\langle\text{eos}\rangle)$$. Then

$$
\mathcal L=-\log\pit(\texttt{4}\given\texttt{2+2=})-\log\pit(\langle\text{eos}\rangle\given\texttt{2+2=4}).
$$

If the model assigns $$0.9$$ to “`4`” and $$0.8$$ to end-of-sequence, the loss is $$0.105+0.223=0.328$$ nats. A perfect model would reach $$0$$; a uniform model over a 150,000-token vocabulary would pay $$\ln150{,}000\approx11.9$$ nats per token.

</div>

{% include practice.html notebook="sft" exercise="2" functions="build_example" %}

## The gradient

Training updates the weights $$\theta$$, so it needs the gradient of the loss with respect to $$\theta$$. The weights affect the loss only through the logits, so we only need to derive the gradient with respect to the logits; backpropagation carries it back to the weights. This gradient is also informative on its own: it shows how the loss changes the model’s predictions.

Write $$z_t\in\R^{\vert \mathcal V\vert }$$ for the logits at position $$t$$, so $$\pit(\cdot\given s_t)=\mathrm{softmax}(z_t)$$. For one response, the chain rule splits the gradient at each position into two factors:

$$
\grad\big(-\log\pit(\bm a\given s_0)\big)=\sum_{t=0}^{T-1}\Big(\frac{\partial z_t}{\partial\theta}\Big)^{\!\top}\frac{\partial}{\partial z_t}\big(-\log\pit(a_t\given s_t)\big).
$$

The first factor says how the weights move the logits; it depends on the network, not on the loss. The second says how the loss wants the logits to move; it is the only place where the loss enters, and it is simple. Since $$-\log\pit(a_t\given s_t)=-z_{t,a_t}+\log\sum_be^{z_{t,b}}$$,

$$
\frac{\partial}{\partial z_t}\big(-\log\pit(a_t\given s_t)\big)=\pit(\cdot\given s_t)-e_{a_t}, \label{eq:ce-grad}
$$

where $$e_{a_t}$$ is the one-hot vector of the correct token: $$1$$ at $$a_t$$ and $$0$$ elsewhere. In words, the gradient is the prediction minus the target.

In the example above, suppose the model gives $$\{\texttt{3},\texttt{4},\texttt{5}\}$$ probabilities $$(0.05,0.9,0.05)$$. The gradient on their logits is $$(0.05,0.9,0.05)-(0,1,0)=(0.05,-0.1,0.05)$$. Gradient descent moves against it: it pushes the logit of the correct token up, and each of the others down in proportion to its probability. As the prediction approaches the target, the push fades to zero.

With the opposite sign, $$e_{a_t}-\pit(\cdot\given s_t)$$ is the gradient of the log-probability itself. It comes back in the next chapter as [the score](policy-gradient#the-score-of-a-softmax-policy) when the model trains on its own samples.

{% include practice.html notebook="sft" exercise="5" functions="ce_grad_logits" %}

## Averaging over tokens {#sec:sft-averaging}

Responses differ in length, so a batch loss has to decide what counts equally: every token or every response. Take $$N$$ responses, where response $$i$$ has $$T_i$$ tokens and $$\ell_{i,t}$$ is the loss of its token $$t$$. The two choices are

$$
\mathcal L_{\text{token}}=\frac{\sum_{i}\sum_{t}\ell_{i,t}}{\sum_{i}T_i},
\qquad
\mathcal L_{\text{seq}}=\frac1N\sum_{i}\frac{1}{T_i}\sum_{t}\ell_{i,t}.
$$

<div class="example" markdown="1">

**Example: one short and one long response**

A batch holds a $$10$$-token response with an average loss of $$2.0$$ per token, and a $$990$$-token response with an average of $$0.5$$.

- **Token average:** $$(10\times2.0+990\times0.5)/1000=0.515$$. The short response has $$1\%$$ of the weight, so its high loss barely shows.
- **Sequence average:** $$(2.0+0.5)/2=1.25$$. Each response has half the weight, so a token of the short one counts $$99$$ times as much as a token of the long one.

</div>

**Use the token average by default.** It is [](#eq:sft) up to a scale factor, so it keeps the maximum-likelihood objective, and it is the most common choice. It suits data whose responses have similar lengths, or whose long responses hold most of what the model should learn, such as reasoning or code.

**Consider the sequence average when short responses matter as much as long ones.** A typical case is a mix of tasks, such as one-word labels next to long essays, where the token average would nearly ignore the labels. The sequence average has two costs. Its gradient is noisier, because a few tokens can carry much of the weight. It also favors brevity: if the same prompt has a short and a long response in the data, the tokens of the short one weigh more, so the model learns to produce it more often than the data does.

To check the choice, track the held-out loss separately for each task or length range. If the short tasks lag under the token average, switch to the sequence average or add more short examples.

In PyTorch the token average is one line:

```python
loss = F.cross_entropy(logits[:, :-1].flatten(0, 1),
                       labels[:, 1:].flatten(),
                       ignore_index=-100)
# labels: the input token ids, with prompt positions set to -100
```

{% include practice.html notebook="sft" exercise="4" functions="sft_loss" %}

## What SFT learns: the demonstrator

Because SFT is maximum likelihood, its optimum can be stated exactly. If the responses come from a demonstrator policy $$\pi_D(\bm a\given s_0)$$, then

$$
\mathcal L_{\text{SFT}}(\theta)=\E_{s_0}\big[\KL\big(\pi_D(\cdot\given s_0)\,\|\,\pit(\cdot\given s_0)\big)\big]+\text{const},
$$

where the constant is the demonstrator’s entropy, averaged over prompts. This is [cross-entropy = entropy + KL](entropy-kl#eq:ce-kl) with the data distribution $$p=\pi_D$$ and the model $$q=\pit$$; the loss on a dataset is a [Monte Carlo estimate](monte-carlo) of that cross-entropy. The entropy does not depend on $$\theta$$, so minimizing the SFT loss minimizes the KL.

This direction of the KL, with the data distribution first, is called the *forward* KL. It is *mass-covering*: the loss is large when the model gives little probability to a response the demonstrator writes, and larger the more often the demonstrator writes it. So the model must spread its probability over everything the demonstrator writes.

<div class="example" markdown="1">

**Example: SFT on the running example**

Suppose annotators answering the [discount prompt](next-token#running-example) wrote A half the time, B $$30\%$$ of the time and C $$20\%$$: $$\pi_D=(0.5,0.3,0.2)$$. Compare three candidate models by their SFT loss (the cross-entropy against $$\pi_D$$):

| model $$\big(\pit(A),\pit(B),\pit(C)\big)$$ | SFT loss  | $$\KL(\pi_D\,\Vert\,\pit)$$ | accuracy |
|:--------------------------------------------|:---------:|:--------------------:|:--------:|
| $$(0.5,0.3,0.2)$$, copies the data          | $$1.030$$ |        $$0$$         | $$0.50$$ |
| $$(0.33,0.33,0.33)$$, uniform               | $$1.099$$ |      $$0.069$$       | $$0.33$$ |
| $$(0.98,0.01,0.01)$$, commits to A          | $$2.313$$ |      $$1.283$$       | $$0.98$$ |

SFT prefers the copy. It strongly penalizes the model that commits to the correct answer, because that model gives almost no probability to B and C, which make up half the data. That is mass-covering at work. The loss is lowest at the data distribution itself, so SFT has no reason to become more accurate than its data. From here on, the SFT model in the running example is $$\pi_{\text{SFT}}=(0.5,0.3,0.2)$$, with accuracy $$0.5$$.

</div>

{% include practice.html notebook="sft" exercise="1" functions="sft_loss_on_distribution, kl_divergence" %}

<details markdown="1">
<summary>Show code</summary>

```python
import numpy as np

pi_D = np.array([0.5, 0.3, 0.2])      # annotators' answers
models = {"copy":    [0.5, 0.3, 0.2],
          "uniform": [1/3, 1/3, 1/3],
          "commit":  [0.98, 0.01, 0.01]}
for name, p in models.items():
    loss = -(pi_D * np.log(p)).sum()        # SFT loss
    kl = (pi_D * np.log(pi_D / np.array(p))).sum()
    print(f"{name:8s} loss={loss:.3f} KL={kl:.3f}")
```

*Output:*

```
copy     loss=1.030 KL=0.000
uniform  loss=1.099 KL=0.069
commit   loss=2.313 KL=1.283
```

</details>

<div class="theorem theorem-proposition" id="prop:sft-ceiling" markdown="1">

**Proposition (The demonstration ceiling)**

If the policy class contains $$\pi_D$$ and data is unlimited, the minimizer of [](#eq:sft) is $$\pit=\pi_D$$, so its expected reward equals the demonstrator’s for every reward function $$R$$: $$J(\pi_{\text{SFT}})=J(\pi_D)$$, where $$J(\pi)=\E_{s_0}\E_{\bm a\sim\pi(\cdot\given s_0)}[R(s_0,\bm a)]$$ is a policy’s expected reward.

</div>

SFT therefore imitates; it does not optimize. With perfect demonstrations that is fine. But real demonstrations are almost never perfect, and SFT copies their mistakes along with their skill: nothing in the objective says which is which.

SFT also reaches this ceiling quickly. In [the figure below](#fig:sft-saturation), the demonstrations pass $$56\%$$ of the time. SFT reaches $$51\%$$ after $$40$$ updates and $$56\%$$ after about $$100$$, and $$200$$ more updates on the same data leave it there.

<figure id="fig:sft-saturation" markdown="1">

![Figure]({{ '/assets/figures/sft-saturation.png' | relative_url }})

<figcaption markdown="span">SFT on a toy language model (8 prompts, 6-token responses; a response passes if at least 4 tokens match a hidden target). The pass rate climbs quickly, then flattens at the pass rate of the demonstrations. Mean over 5 seeds; the band is $$\pm2$$ standard errors.</figcaption>
</figure>

The ceiling assumes that responses are *sampled* from the model at [temperature](sampling#decoding-settings-change-the-distribution) $$1$$, as in the definition of $$J$$. Decoding can change the accuracy without any training. [Greedy decoding](sampling#greedy-decoding-versus-sampling) always takes the most likely option, so on the running example, treating each answer as one option, the SFT model always answers A and scores $$100\%$$. That works only because A is the most common answer in the demonstrations: if B were, greedy decoding would score $$0\%$$.

## Exposure bias

The ceiling is not SFT’s only limit. Another comes from training on text the model did not write.

<div class="pitfall" markdown="1">

**Pitfall: exposure bias**

During SFT the model always conditions on the demonstrator’s prefix $$s_t$$; at test time it conditions on its *own*. A small per-token error rate $$\epsilon$$ can therefore compound: once the model drifts into prefixes the demonstrator never produced, it has no training signal for how to recover. For imitation learning in general, the expected cost can grow like $$\epsilon T^2$$ in the worst case, rather than $$\epsilon T$$ ([Ross, Gordon, and Bagnell 2011](#ref-ross2011)). Training on the model’s *own* samples, as [rejection sampling](rejection-sampling) does, reduces this problem.

</div>

## Which weights SFT trains {#sec:sft-weights}

SFT starts from the pretrained weights and continues training them; it does not add a new model. In *full fine-tuning* every parameter is updated. In *parameter-efficient* fine-tuning, most weights are frozen and a small number of new ones are trained. The most common method is LoRA ([Hu and others 2022](#ref-hu2022)). It freezes every pretrained weight and adapts some of the weight matrices, usually the linear layers in each transformer block (the attention projections and the MLP); embeddings and layer norms get no update. Each chosen matrix $$W\in\R^{d\times k}$$ gets its own trainable low-rank update:

$$
W'=W+\frac{\alpha}{r}BA,\qquad B\in\R^{d\times r},\ A\in\R^{r\times k},\ r\ll\min(d,k),
$$

where $$r$$ is the rank of the update and $$\alpha$$ is a fixed scaling constant.

For one $$4096\times4096$$ projection, full fine-tuning trains $$16.8$$ million parameters; LoRA with $$r=16$$ trains $$2\cdot4096\cdot16=131{,}072$$, about $$0.8\%$$. For a model of this width, the share across all weights is below $$1\%$$ too.

$$B$$ is initialized to zero, so training starts exactly at the pretrained model. A convenient side effect: turning the adapter off recovers the model that training started from, so there is no need to store a second, frozen copy of it.

## SFT in practice

-   **Hyperparameters.** Typical full fine-tuning uses a learning rate around $$10^{-5}$$ with warmup and decay, for two or three epochs; LoRA uses a larger rate, around $$10^{-4}$$. More epochs keep lowering the training loss but can make the model worse: it starts to memorize the exact wording of the demonstrations.

-   **Packing.** Examples vary in length, so several are concatenated into one fixed-length sequence, with attention masked so that each example sees only its own tokens. This avoids wasting compute on padding.

-   **What to watch.** Held-out loss on SFT data tells you how well the model imitates the demonstrations; it does not tell you whether answers are good. Evaluate on the tasks you care about, and read samples.

-   **Why it comes first.** SFT is the usual warm start for more advanced methods. It is cheap and stable, and it teaches the chat format, instruction following and a style of reasoning. Most methods in later chapters learn from the model’s own responses, so the model must already write a good one some of the time: if every attempt fails, none of them shows what works.

**The limit, and what comes next.** SFT needs someone to write good responses, and it reproduces whatever mix of good and bad responses they wrote. On the running example, sampling at temperature $$1$$, it is stuck at $$50\%$$ accuracy. To do better, the model needs feedback on its *own* answers, and the cheapest source of feedback is a checker. [The next page](rejection-sampling) turns that feedback into a training method.

## References

Hu, Edward J., and others. 2022. “LoRA: Low-Rank Adaptation of Large Language Models.” In *International Conference on Learning Representations*.
{: #ref-hu2022 .csl-entry}

Ross, Stéphane, Geoffrey Gordon, and Drew Bagnell. 2011. “A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.” In *International Conference on Artificial Intelligence and Statistics*.
{: #ref-ross2011 .csl-entry}

Zhou, Chunting, and others. 2023. “LIMA: Less Is More for Alignment.” In *Advances in Neural Information Processing Systems*.
{: #ref-zhou2023lima .csl-entry}
