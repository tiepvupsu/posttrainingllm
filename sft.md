---
layout: "section"
lang: "en"
title: "Supervised fine-tuning (SFT)"
slug: "sft"
permalink: "/sft"
---

*Supervised fine-tuning* (SFT) uses the first of [the three signals](sft-and-rejection-sampling#three-kinds-of-signal), demonstrations: it trains the model on examples of good responses, with the same next-token objective as pretraining. It is usually the first post-training stage.

## The data: prompts and responses

An SFT example is a pair: a prompt $$s_0$$ and a good response $$\bm a$$, written by a person or by a stronger model. Before training, the pair is laid out with the model’s chat template ([Special tokens and the chat template](tokens#sec:chat-template)): everything up to the assistant-turn marker is the prompt, and the rest, including the closing end-of-turn token, is the response. Learning to emit that token is how the model learns to stop.

Datasets are small by pretraining standards: from about a thousand carefully written examples, which is already enough to teach format and style ([Zhou and others 2023](#ref-zhou2023lima)), to a few million for broad instruction following. Quality and diversity matter more than size.

## The loss

SFT minimizes the negative log-likelihood of the responses given their prompts:

$$
\mathcal L_{\text{SFT}}(\theta)=-\E_{(s_0,\bm a)\sim\mathcal D}\Big[\sum_{t=0}^{T-1}\log\pit(a_t\given s_t)\Big],
\qquad s_t=(s_0,a_0,\dots,a_{t-1}). \label{eq:sft}
$$

The only difference from pretraining is which tokens count: the loss is applied to response tokens only. Prompt tokens are *masked* out, because we want the model to learn to answer, not to write prompts.

<div class="derivation" markdown="1">

**Step by step: where the SFT loss comes from**

**1. Maximum likelihood.** We have pairs (prompt $$s_0$$, good response $$\bm a$$) and want a model under which those responses are likely given their prompts. The standard estimator maximizes the average log-probability of the data, or equivalently minimizes its negative:

$$
\mathcal L_{\text{SFT}}(\theta)=-\E_{(s_0,\bm a)\sim\mathcal D}\big[\log\pit(\bm a\given s_0)\big].
$$

This is the same principle as fitting a logistic regression: choose the parameters that make the observed outcomes most probable.

**2. Split the response into tokens.** By [the sequence probability](next-token#eq:seq-prob), $$\log\pit(\bm a\given s_0)=\sum_t\log\pit(a_t\given s_t)$$. Substituting into step 1 gives [](#eq:sft). Each term $$-\log\pit(a_t\given s_t)$$ is the cross-entropy between the model’s softmax and the one-hot vector of the correct token ([Entropy, cross-entropy, and KL](entropy-kl#definitions)), which is why SFT is often described as “next-token cross-entropy on the response.”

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

Training follows the gradient of this loss, and its form is simplest with respect to the logits. Write $$z\in\R^{\vert \mathcal V\vert }$$ for the logits at position $$t$$, so $$\pit(\cdot\given s_t)=\mathrm{softmax}(z)$$. Since $$\log\mathrm{softmax}(z)_a=z_a-\log\sum_be^{z_b}$$,

$$
\frac{\partial}{\partial z}\big(-\log\pit(a_t\given s_t)\big)=\pit(\cdot\given s_t)-e_{a_t}. \label{eq:ce-grad}
$$

The gradient is “predicted distribution minus target.” In the example, if the model’s probabilities over $$\{\texttt{3},\texttt{4},\texttt{5}\}$$ (ignoring the rest of the vocabulary) are $$(0.05,0.9,0.05)$$, the gradient on those logits is $$(0.05,-0.1,0.05)$$: gradient descent raises the logit of the correct token and lowers the others in proportion to how much probability they took. The same vector with the opposite sign, $$\nabla_z\log\pi(a)=e_a-\pi$$, is the gradient of the log-probability of $$a$$; it comes back as [the score](policy-gradient#the-score-of-a-softmax-policy) when the model trains on its own samples.

{% include practice.html notebook="sft" exercise="5" functions="ce_grad_logits" %}

## Averaging over tokens {#sec:sft-averaging}

Equation [](#eq:sft) sums over tokens and averages over examples, so long responses contribute more to the gradient than short ones. Implementations differ: averaging over all response tokens in the batch (each token weighs the same) is the most common; averaging per sequence first (each example weighs the same) is the other option. The choice changes how much the model learns from long versus short responses. In PyTorch the token-averaged loss is one line:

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

where the constant is the demonstrator’s entropy, averaged over prompts; it does not depend on $$\theta$$. This is [cross-entropy = entropy + KL](entropy-kl#eq:ce-kl) with the data distribution $$p=\pi_D$$ and the model $$q=\pit$$: the demonstrations are samples from $$\pi_D$$, so the SFT loss is a [Monte Carlo estimate](monte-carlo) of the cross-entropy, and minimizing it minimizes the KL. This direction of the KL, with the data distribution first, is called the *forward* KL. It is *mass-covering*: the model is penalized for assigning low probability to anything the demonstrator does.

<div class="example" markdown="1">

**Example: SFT on the running example**

Suppose annotators answering the [discount prompt](next-token#running-example) wrote A half the time, B $$30\%$$ of the time and C $$20\%$$: $$\pi_D=(0.5,0.3,0.2)$$. Compare three candidate models by their SFT loss (the cross-entropy against $$\pi_D$$):

| model $$\big(\pit(A),\pit(B),\pit(C)\big)$$ | SFT loss  | $$\KL(\pi_D\,\Vert\,\pit)$$ | accuracy |
|:--------------------------------------------|:---------:|:--------------------:|:--------:|
| $$(0.5,0.3,0.2)$$, copies the data          | $$1.030$$ |        $$0$$         | $$0.50$$ |
| $$(0.33,0.33,0.33)$$, uniform               | $$1.099$$ |      $$0.069$$       | $$0.33$$ |
| $$(0.98,0.01,0.01)$$, commits to A          | $$2.313$$ |      $$1.283$$       | $$0.98$$ |

SFT prefers the copy and strongly penalizes the model that commits to the correct answer, because forward KL charges heavily for putting little probability where the data has a lot. That is mass-covering at work. The loss is lowest at the data distribution itself, so SFT has no reason to become more accurate than its data. From here on, the SFT model in the running example is $$\pi_{\text{SFT}}=(0.5,0.3,0.2)$$, with accuracy $$0.5$$.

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
<div class="proof" markdown="1">

*Proof.* By the identity above, minimizing the loss minimizes the KL, which is nonnegative and zero iff $$\pit(\cdot\given s_0)=\pi_D(\cdot\given s_0)$$ for $$s_0$$-almost every prompt. Equal policies give equal distributions over $$(s_0,\bm a)$$, hence equal expected reward. ◻

</div>

SFT therefore imitates; it does not optimize. With perfect demonstrations that is fine. With imperfect ones, it copies the mistakes along with the skill, and nothing in the objective says which is which. [The figure below](#fig:sft-saturation) shows how quickly SFT saturates. The demonstrations pass $$56\%$$ of the time. SFT reaches $$51\%$$ after $$40$$ updates and $$56\%$$ after about $$100$$, and $$200$$ more updates on the same data leave it there.

<figure id="fig:sft-saturation" markdown="1">

![Figure]({{ '/assets/figures/sft-saturation.png' | relative_url }})

<figcaption markdown="span">SFT on a toy language model (8 prompts, 6-token responses; a response passes if at least 4 tokens match a hidden target). The pass rate climbs quickly, then flattens at the pass rate of the demonstrations. Mean over 5 seeds; the band is $$\pm2$$ standard errors.</figcaption>
</figure>

The ceiling assumes that responses are *sampled* from the model at [temperature](sampling#decoding-settings-change-the-distribution) $$1$$, as in the definition of $$J$$. Decoding can change the accuracy without any training. [Greedy decoding](sampling#greedy-decoding-versus-sampling) always takes the most likely option. Treating each answer as one option, $$\pi_{\text{SFT}}=(0.5,0.3,0.2)$$ then always answers A and scores $$100\%$$ on this prompt. That works only because A is the most common answer in the demonstrations: if B were the most common, greedy decoding would score $$0\%$$.

## Exposure bias

<div class="pitfall" markdown="1">

**Pitfall: exposure bias**

During SFT the model always conditions on the demonstrator’s prefix $$s_t$$; at test time it conditions on its *own*. A small per-token error rate $$\epsilon$$ can therefore compound: once the model drifts into prefixes the demonstrator never produced, it has no training signal for how to recover. For imitation learning in general, the expected cost can grow like $$\epsilon T^2$$ in the worst case, rather than $$\epsilon T$$ ([Ross, Gordon, and Bagnell 2011](#ref-ross2011)). Training on the model’s *own* samples, as [rejection sampling](rejection-sampling) does, reduces this problem.

</div>

## Which weights SFT trains {#sec:sft-weights}

SFT starts from the pretrained weights and continues training them; it does not add a new model. In *full fine-tuning* every parameter is updated. In *parameter-efficient* fine-tuning, most weights are frozen and a small number of new ones are trained. The most common is LoRA ([Hu and others 2022](#ref-hu2022)): for a frozen weight matrix $$W\in\R^{d\times k}$$, train a low-rank update

$$
W'=W+\frac{\alpha}{r}BA,\qquad B\in\R^{d\times r},\ A\in\R^{r\times k},\ r\ll\min(d,k),
$$

where $$r$$ is the rank of the update and $$\alpha$$ is a fixed scaling constant.

For a $$4096\times4096$$ projection, full fine-tuning trains $$16.8$$ million parameters; LoRA with $$r=16$$ trains $$2\cdot4096\cdot16=131{,}072$$, about $$0.8\%$$. $$B$$ is initialized to zero, so training starts exactly at the pretrained model. A convenient side effect: turning the adapter off recovers the model that training started from, so there is no need to store a second, frozen copy of it.

## SFT in practice

-   **Hyperparameters.** Typical full fine-tuning uses a learning rate around $$10^{-5}$$ with warmup and decay, for two or three epochs; LoRA uses a larger rate, around $$10^{-4}$$. More epochs keep lowering the training loss but can make the model worse: it starts to memorize the exact wording of the demonstrations.

-   **Packing.** Examples vary in length, so several are concatenated into one fixed-length sequence, with attention masked so that each example sees only its own tokens. This avoids wasting compute on padding.

-   **What to watch.** Held-out loss on SFT data tells you how well the model imitates the demonstrations; it does not tell you whether answers are good. Evaluate on the tasks you care about, and read samples.

-   **Why it comes first.** SFT is cheap and stable. It teaches the chat format, instruction following and a style of reasoning, which gives the later stages a reasonable model to start from.

**The limit, and what comes next.** SFT needs someone to write good responses, and it reproduces whatever mix of good and bad responses they wrote. On the running example, sampling at temperature $$1$$, it is stuck at $$50\%$$ accuracy. To do better, the model must be told which of its *own* answers are good, and the cheapest way to tell it is a checker. Before a checker can score the model’s answers, they have to be sampled in the right way: that is [the next page](training-samples).

## References

Hu, Edward J., and others. 2022. “LoRA: Low-Rank Adaptation of Large Language Models.” In *International Conference on Learning Representations*.
{: #ref-hu2022 .csl-entry}

Ross, Stéphane, Geoffrey Gordon, and Drew Bagnell. 2011. “A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.” In *International Conference on Artificial Intelligence and Statistics*.
{: #ref-ross2011 .csl-entry}

Zhou, Chunting, and others. 2023. “LIMA: Less Is More for Alignment.” In *Advances in Neural Information Processing Systems*.
{: #ref-zhou2023lima .csl-entry}
