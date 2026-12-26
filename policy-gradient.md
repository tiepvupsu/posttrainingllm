---
layout: "section"
lang: "en"
title: "Policy Gradient"
slug: "policy-gradient"
permalink: "/policy-gradient"
---

[Rejection sampling](rejection-sampling) makes a yes-or-no choice: train on a sample or throw it away. This page replaces that choice with a weight, the sample's reward, and shows that the resulting update follows the gradient of the expected reward. We work with one prompt, first with a reward that is always the same for the same response, then with a noisy one.

## Reward-weighted steps {#the-intuition}

An [SFT](sft) step on a response makes that response more likely. Rejection sampling takes this step on the samples that pass and skips the rest: every sample has weight $$1$$ or $$0$$. But a reward can say more than pass or fail. So keep every sample, and let its reward scale its step:

-   **High reward,** say $$1$$: a full step. The response becomes more likely.
-   **Low reward,** say $$0.2$$: a fifth of a step. The response becomes slightly more likely.
-   **Negative reward,** say $$-0.5$$: half a step backward. The response becomes less likely.

The rule sounds sensible, but is it right? To find out, we write down what we want and derive the update that achieves it. The derivation arrives at this same rule.

## The expected reward {#the-goal}

Take one prompt $$s_0$$. In reinforcement learning (RL) terms the model is a [*policy*](policy-gradient-intro): a rule $$\pit(\cdot\given s_0)$$ that gives each possible response $$\bm a$$ a probability. Each response gets a reward $$R(s_0,\bm a)$$, such as a checker's score. We want to raise the expected reward of the model's own responses,

$$
J(\theta)=\E_{\bm a\sim\pit(\cdot\given s_0)}\big[R(s_0,\bm a)\big]=\sum_{\bm a}\pit(\bm a\given s_0)\,R(s_0,\bm a).
$$

**One action is a whole response.** The model still writes token by token, but here we treat the whole response as a single *action*, with a single reward at the end. The other view, in which each token is an action, is discussed later, in Part II.

<div class="example" markdown="1">

**Example: the expected reward on the running example**

The [discount prompt](next-token#running-example) has three answers, with probabilities $$\pit=(0.5,0.3,0.2)$$ for A, B and C. The answer key gives $$R=(1,0,0)$$, so $$J=0.5(1)+0.3(0)+0.2(0)=0.5$$: the expected reward is the probability of answering A. Raising $$J$$ means moving probability from B and C to A.

</div>

**The reward does not depend on $$\theta$$.** The response depends on $$\theta$$, and the reward depends on the response, so it may seem that $$R$$ depends on $$\theta$$ too. It does not: $$R(s_0,\bm a)$$ is the reward of one fixed response, regardless of $$\theta$$. The weights change only *how often* each response is sampled, so their whole effect on $$J$$ is in the probabilities $$\pit(\bm a\given s_0)$$.

<div class="example" markdown="1">

**Example: a loaded die**

Think of a die that pays the number it shows, where $$\theta$$ sets how the die is loaded:

-   **Fair die:** every face has probability $$1/6$$, and the average payout is $$3.5$$.
-   **Loaded die:** face $$6$$ has probability $$1/2$$ and the others $$1/10$$ each. The average payout is $$\frac1{10}(1+2+3+4+5)+\frac12(6)=4.5$$.

The average payout went up, yet face $$6$$ still pays $$6$$. Only the chances moved.

</div>

## Gradient ascent

We raise $$J$$ by repeatedly stepping the weights along its gradient, with a step size $$\eta$$:

$$
\theta\gets\theta+\eta\,\grad J(\theta). \label{eq:ascent}
$$

This is ordinary training with the sign flipped. Supervised learning lowers a loss, so it steps *against* the gradient (gradient descent); here we raise a reward, so we step *along* it. Equivalently, it is gradient descent on the loss $$-J$$.

Computing $$\grad J$$ exactly means summing over every possible response, which is impractical. Sampling can estimate an expectation under the model, a sum weighted by the probabilities $$\pit(\bm a\given s_0)$$. However, $$\grad J=\sum_{\bm a}R(s_0,\bm a)\,\grad\pit(\bm a\given s_0)$$ is weighted by their *gradients* instead, so it is not directly an expectation. The log-derivative trick rewrites it exactly as one, which sampling can then estimate.

## The log-derivative trick

<div class="theorem theorem-lemma" id="lem:score" markdown="1">

**Lemma (Log-derivative trick)**

For any distribution $$p_\theta$$ differentiable in $$\theta$$ and any function $$f$$ that does not depend on $$\theta$$,

$$
\grad\,\E_{z\sim p_\theta}[f(z)]=\E_{z\sim p_\theta}\big[f(z)\,\grad\log p_\theta(z)\big]. \label{eq:score}
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the log-derivative trick**

1. **Write the expectation as a sum.**

   $$
   \E_{z\sim p_\theta}[f(z)]=\sum_zp_\theta(z)\,f(z).
   $$

2. **Differentiate.** Each $$f(z)$$ is a fixed number, just as a response's reward is, so only the probabilities change:

   $$
   \grad\sum_zp_\theta(z)\,f(z)=\sum_zf(z)\,\grad p_\theta(z).
   $$

3. **Use the derivative of the logarithm.** Since $$\grad\log p_\theta(z)=\grad p_\theta(z)/p_\theta(z)$$ wherever $$p_\theta(z)>0$$, which always holds for a softmax,

   $$
   \grad p_\theta(z)=p_\theta(z)\,\grad\log p_\theta(z).
   $$

4. **Substitute, and recognize an expectation again.**

   $$
   \begin{aligned}
   \sum_zf(z)\,\grad p_\theta(z)&=\sum_zp_\theta(z)\,f(z)\,\grad\log p_\theta(z)\\
   &=\E_{z\sim p_\theta}\big[f(z)\,\grad\log p_\theta(z)\big].
   \end{aligned}
   $$

</div>

The right-hand side of [](#eq:score) is again an expectation under $$p_\theta$$, so now we can estimate it by sampling: draw several $$z$$, compute $$f(z)\,\grad\log p_\theta(z)$$ for each, and average ([Monte Carlo estimates](monte-carlo)). Only $$\log p_\theta$$ is differentiated, never $$f$$, so the reward may be a black box.

## The gradient of the expected reward

Applying the [log-derivative trick](#lem:score) with $$z=\bm a$$ and $$f=R$$ gives the *policy gradient*, the gradient of the policy's expected reward:

$$
\grad J(\theta)=\E_{\bm a\sim\pit(\cdot\given s_0)}\big[R(s_0,\bm a)\,\grad\log\pit(\bm a\given s_0)\big]. \label{eq:pg}
$$

The vector $$\grad\log\pit(\bm a\given s_0)$$ is called the *score* of the response. It is the direction of an SFT step on $$\bm a$$: the SFT loss on one example is $$-\log\pit(\bm a\given s_0)$$ ([the SFT loss](sft#eq:sft)), and a training step moves against the gradient of the loss. So the policy gradient is the rule we guessed: **SFT on the model's own samples, with each sample weighted by its reward.**

The log-probability of a response of $$T$$ tokens is the sum of its tokens' log-probabilities ([the probability of a whole response](next-token#eq:seq-prob)), so its score is the sum of the per-token scores,

$$
\grad\log\pit(\bm a\given s_0)=\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t),
$$

which one backward pass computes. Every token in the response gets the same weight: the reward of the whole response.

## The score of a softmax policy

To compute scores by hand, go back to the running example. The model chooses among three answers, so we can write it as a softmax over three logits, one per whole answer, $$\theta=(\theta_A,\theta_B,\theta_C)$$: $$\pit(a)=e^{\theta_a}/\sum_be^{\theta_b}$$. Its score is [the SFT gradient on the logits](sft#eq:ce-grad) with the sign flipped:

$$
\grad\log\pit(a)=e_a-\pit, \label{eq:softmax-score}
$$

where $$e_a$$ is the one-hot vector of $$a$$, for example $$e_A=(1,0,0)$$. For $$\pit=(0.5,0.3,0.2)$$:

$$
e_A-\pit=(0.5,-0.3,-0.2),\quad e_B-\pit=(-0.5,0.7,-0.2),\quad e_C-\pit=(-0.5,-0.3,0.8).
$$

A step along $$e_A-\pit$$ raises the logit of A and lowers those of B and C, each in proportion to its probability.

{% include practice.html notebook="policy_gradient" exercise="1" functions="softmax, softmax_score" %}

## The exact gradient for a softmax

With only three answers, we can also compute the average in [](#eq:pg) exactly. This gives the true gradient, which a sampled estimate should match on average, and shows which way each answer moves. Write $$\mu_a$$ for the *mean reward* of answer $$a$$, so that the result also holds [when the reward is noisy](#when-the-reward-is-noisy). The answer key always gives an answer the same reward, so here $$\mu=R=(1,0,0)$$. Then

$$
\frac{\partial J}{\partial\theta_k}=\pit(k)\big(\mu_k-J(\theta)\big). \label{eq:softmax-exact}
$$

<div class="derivation" markdown="1">

**Step by step: the exact softmax gradient**

1. **Write the policy gradient as a sum over answers.** By [](#eq:pg) and [](#eq:softmax-score), with reward $$\mu_a$$ for answer $$a$$,

   $$
   \grad J=\sum_a\pit(a)\,\mu_a\,(e_a-\pit).
   $$

2. **Take component $$k$$, and split the sum in two.**

   $$
   \frac{\partial J}{\partial\theta_k}=\sum_a\pit(a)\,\mu_a\,(e_a)_k-\pit(k)\sum_a\pit(a)\,\mu_a.
   $$

3. **Simplify each part.** $$(e_a)_k$$ is $$1$$ only when $$a=k$$, so the first sum keeps one term. The second sum is $$J$$:

   $$
   \sum_a\pit(a)\,\mu_a\,(e_a)_k=\pit(k)\,\mu_k,\qquad\sum_a\pit(a)\,\mu_a=J(\theta).
   $$

4. **Combine.**

   $$
   \frac{\partial J}{\partial\theta_k}=\pit(k)\,\mu_k-\pit(k)\,J(\theta)=\pit(k)\big(\mu_k-J(\theta)\big).
   $$

</div>

The logit of answer $$k$$ rises exactly when $$k$$ beats the policy's own average $$J$$, and the change is scaled by how often $$k$$ is sampled. With the answer key, $$J=0.5$$ and the gradient is $$(0.5\cdot0.5,\ 0.3\cdot(-0.5),\ 0.2\cdot(-0.5))=(0.25,-0.15,-0.10)$$: A goes up, B and C go down. Comparing each answer with the average $$J$$ is the idea that [baselines](baselines) build on.

{% include practice.html notebook="policy_gradient" exercise="2" functions="exact_gradient" %}

## REINFORCE

For a real model the average must be estimated from samples. The simplest algorithm that does so is REINFORCE ([Williams 1992](#ref-williams1992)):

1.  Sample a response $$\bm a\sim\pit(\cdot\given s_0)$$.
2.  Score it to get $$R(s_0,\bm a)$$.
3.  Take the ascent step [](#eq:ascent) with this one-sample estimate in place of $$\grad J$$: $$\theta\gets\theta+\eta\,R(s_0,\bm a)\,\grad\log\pit(\bm a\given s_0)$$.

With a batch of samples, average their updates. In code this is the SFT loss with a weight per sample: `loss = -(R * logp).mean()`, where `logp` is the summed log-probability of each response.

<div class="example" markdown="1">

**Example: REINFORCE on the running example**

Take $$\pit=(0.5,0.3,0.2)$$ and the answer key's rewards $$R=(1,0,0)$$ again.

-   If we sample A ($$50\%$$ of the time), the update direction is $$1\cdot(e_A-\pit)=(0.5,-0.3,-0.2)$$.
-   If we sample B or C, $$R=0$$, so the update is zero.

The average update is $$0.5\cdot(0.5,-0.3,-0.2)=(0.25,-0.15,-0.10)$$, the exact gradient above. But half the samples change nothing: a wrong answer is pushed down only indirectly, when A goes up. With these rewards, REINFORCE learns no more from bad samples than rejection sampling does.

</div>

{% include practice.html notebook="policy_gradient" exercise="3" functions="reinforce_step" %}

## Rejection sampling as REINFORCE

With a pass/fail checker, $$R\in\{0,1\}$$, the expected reward of a prompt is its *pass rate* $$p(s_0)$$, and REINFORCE gives each passing sample weight $$1$$ and each failing one weight $$0$$. That is [rejection sampling](rejection-sampling): SFT on the samples that pass, nothing on the rest. So rejection sampling follows the policy gradient of the pass rate, with no baseline:

$$
\E_{\bm a\sim\pit(\cdot\given s_0)}\big[\1[R=1]\,\grad\log\pit(\bm a\given s_0)\big]=\grad p(s_0), \label{eq:filtered-sft}
$$

where the *indicator* $$\1[R=1]$$ is $$1$$ if the sample passes and $$0$$ otherwise. It climbs the right objective, and it shares REINFORCE's limits below. The match is exact only while the samples come from the current model. In practice, rejection sampling draws one large batch and trains on it for a while, so later updates use samples from an older model; REINFORCE draws new samples for every update.

{% include practice.html notebook="policy_gradient" exercise="4" functions="reinforce_loss, filtered_sft_loss" %}

## Noisy rewards {#when-the-reward-is-noisy}

So far the checker always gave an answer the same reward. A checker can also be noisy: an LLM judge sampled at temperature $$1$$, or a flaky unit test, can fail a correct answer one time and pass it the next. The reward $$r$$ we see is then random, and the goal is to raise the *mean* reward, $$J(\theta)=\sum_a\pit(a)\,\mu_a$$, where $$\mu_a$$ is the mean reward of answer $$a$$.

<div class="example" markdown="1">

**Example: the noisy running example**

An LLM judge checks the answer to the discount prompt: reward $$1$$ for a pass, $$0$$ for a fail. It passes A $$70\%$$ of the time, B $$50\%$$ (its confident tone fools the judge) and C $$20\%$$:

$$
\mu=(\mu_A,\mu_B,\mu_C)=(0.7,\ 0.5,\ 0.2).
$$

We do not know $$\mu$$; we see only the verdicts on the answers we sample. The SFT policy $$(0.5,0.3,0.2)$$ earns, on average, $$J=0.5(0.7)+0.3(0.5)+0.2(0.2)=0.54$$ passes per answer.

</div>

A problem like this, with a few actions and a random reward for the one chosen, is called a *bandit*, and its actions are called *arms*, after a row of slot machines ("one-armed bandits") with different payout rates.

**REINFORCE needs no change.** Given the answer $$a$$, the reward $$r$$ averages to $$\mu_a$$, and the score does not depend on $$r$$. So for each answer the update $$r\,\grad\log\pit(a)$$ averages to $$\mu_a\,\grad\log\pit(a)$$, and over the answers this is [](#eq:pg) with reward $$\mu$$:

$$
\E\big[r\,\grad\log\pit(a)\big]=\grad J(\theta).
$$

**What changes is the noise.** A single update is now noisy for two reasons: it shows only one answer, and that answer's reward is itself random.

<div class="example" markdown="1">

**Example: one noisy update against the average**

By [](#eq:softmax-exact), with $$J=0.54$$, the average update is $$\big(0.5(0.16),\ 0.3(-0.04),\ 0.2(-0.34)\big)=(0.08,\ -0.012,\ -0.068)$$: A goes up, and B, slightly below average, goes down a little. Now suppose we sample B and the judge passes it, which happens in $$0.3\times0.5=15\%$$ of the updates. That one update is $$1\cdot(e_B-\pit)=(-0.5,\ 0.7,\ -0.2)$$: it raises B, lowers A, and is much larger than the average.

</div>

No single reward can be trusted, and none needs to be. With a small step size, each update moves the weights only a little. Over many steps the noise largely cancels, and the weights follow the average update, the true gradient. No answer's mean reward is ever estimated, so this works even for a language model, which rarely writes the same long response twice.

After $$2{,}000$$ updates on the noisy example, the policy picks A $$99\%$$ of the time.

<details markdown="1">
<summary>Show code</summary>

One REINFORCE run on the noisy example. The update line gives away exercise 3 above.

```python
rng = np.random.default_rng(0)
mu = np.array([0.7, 0.5, 0.2])          # the judge's pass rates
theta = np.log([0.5, 0.3, 0.2])         # start at the SFT policy
for step in range(2000):
    pi = np.exp(theta) / np.exp(theta).sum()
    a = rng.choice(3, p=pi)             # sample an answer
    r = float(rng.random() < mu[a])     # pass or fail
    theta += 0.1 * r * (np.eye(3)[a] - pi)
print(np.round(pi, 2))
```

*Output:*

```
[0.99 0.01 0.  ]
```

</details>

**The limits of REINFORCE.** A bad sample with reward $$0$$ gives a zero update: wrong answers go down only when a good sample pushes A up, as the example showed. When every reward is positive, it pushes every sampled answer up, good or bad. And a one-sample update scatters widely around the true gradient, even with an exact checker: in the example it is $$(0.5,-0.3,-0.2)$$ or zero, around an average of $$(0.25,-0.15,-0.10)$$. [Baselines](baselines) ease all three limits with one change, subtracting a constant from the reward.

**It is only as good as the reward.** REINFORCE, like rejection sampling and every method that learns from a reward, raises whatever the checker rewards. A noisy checker that sometimes passes a wrong answer is fine on average, as long as the right answer has the highest mean reward ([noisy rewards](#when-the-reward-is-noisy)). A checker that reliably rewards a wrong answer more than the right one is worse: the model learns the wrong answer. This is reward hacking. A penalty for drifting from the starting model, discussed in the next chapter, can limit it, but only a better reward fixes it. Further reading: [Williams (1992)](#ref-williams1992); [Sutton and Barto (2018), chapter 13](#ref-sutton2018).

## References

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}

Williams, Ronald J. 1992. "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning." *Machine Learning* 8: 229–56.
{: #ref-williams1992 .csl-entry}
