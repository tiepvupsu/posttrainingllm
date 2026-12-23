---
layout: "section"
lang: "en"
title: "The log-derivative trick and REINFORCE"
slug: "policy-gradient"
permalink: "/policy-gradient"
---

[Rejection sampling](rejection-sampling) keeps the model's good samples and throws the bad ones away. Can the model also learn from the bad ones? To answer that, we stop deciding which samples to keep and ask a more basic question: in which direction should the weights move to raise the expected reward? The answer is the *policy gradient*. This page derives it for one prompt; [the next page](pg-baselines) uses it to learn from bad samples.

## The goal

Take one prompt $$s_0$$. The model, or *policy*, $$\pit(\cdot\given s_0)$$ gives each possible response $$\bm a$$ a probability, and each response gets a reward $$R(s_0,\bm a)$$, such as a checker's score. We want to raise the expected reward of the model's own responses,

$$
J(\theta)=\E_{\bm a\sim\pit(\cdot\given s_0)}\big[R(s_0,\bm a)\big]=\sum_{\bm a}\pit(\bm a\given s_0)\,R(s_0,\bm a).
$$

<div class="example" markdown="1">

**Example: the goal on the running example**

The discount prompt has three answers, with probabilities $$\pit=(0.5,0.3,0.2)$$ for A, B and C. The answer key gives $$R=(1,0,0)$$, so $$J=0.5(1)+0.3(0)+0.2(0)=0.5$$: the expected reward is the probability of answering A. Raising $$J$$ means moving probability from B and C to A.

</div>

**One action is a whole response.** Here the model makes a single choice, the whole response, and gets a single reward at the end. It still writes the response token by token, but we treat it as one *action* whose log-probability is the sum over its tokens ([the probability of a whole response](next-token#eq:seq-prob)). Part II takes the other view, in which each token is an action.

The difficulty: $$\theta$$ appears in the *distribution we sample from*, not inside $$R$$, and $$R$$ itself (a unit test, an answer key) has no gradient. One identity gets around both problems.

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

1. **Write the expectation as a sum.** $$\E_{z\sim p_\theta}[f(z)]=\sum_zp_\theta(z)f(z)$$.
2. **Differentiate.** $$f$$ does not depend on $$\theta$$, so only the probabilities change: $$\grad\sum_zp_\theta(z)f(z)=\sum_zf(z)\,\grad p_\theta(z)$$.
3. **Use $$\grad\log p=\grad p/p$$.** This is the chain rule for the logarithm. Rearranged, $$\grad p_\theta(z)=p_\theta(z)\,\grad\log p_\theta(z)$$ wherever $$p_\theta(z)>0$$.
4. **Recognize an expectation again.** $$\sum_zf(z)\,p_\theta(z)\,\grad\log p_\theta(z)=\E_{z\sim p_\theta}\big[f(z)\,\grad\log p_\theta(z)\big]$$.

</div>

The right-hand side is an average over samples from the model, so it can be *estimated* by sampling: draw $$z$$, compute $$f(z)\,\grad\log p_\theta(z)$$, average ([Monte Carlo estimates](monte-carlo)). We never differentiate $$f$$, which is why the reward may be a black box, and we never differentiate through the sampling step.

The vector $$\grad\log p_\theta(z)$$ is called the *score*. For a language model it is the gradient that SFT computes on a response, with the opposite sign: the SFT loss on one example is $$-\log\pit(\bm a\given s_0)$$ ([the SFT loss](sft#eq:sft)). Since the log-probability of a response is the sum of its tokens' log-probabilities ([the probability of a whole response](next-token#eq:seq-prob)), its score is the sum of the per-token scores,

$$
\grad\log\pit(\bm a\given s_0)=\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t),
$$

which one backward pass computes. Every token in the response gets the same weight: the reward of the whole response.

## The score of a softmax policy

In the running example the model chooses among three answers, so we can write it as a softmax over three logits, one per whole answer, $$\theta=(\theta_A,\theta_B,\theta_C)$$: $$\pit(a)=e^{\theta_a}/\sum_be^{\theta_b}$$. Its score has a simple form, used in every example from here on:

$$
\grad\log\pit(a)=e_a-\pit, \label{eq:softmax-score}
$$

where $$e_a$$ is the one-hot vector of $$a$$, for example $$e_A=(1,0,0)$$.

<div class="derivation" markdown="1">

**Step by step: the score of a softmax**

1. **Take the log.** $$\log\pit(a)=\theta_a-\log\sum_be^{\theta_b}$$.
2. **Differentiate with respect to one logit $$\theta_k$$.** The first term has derivative $$1$$ if $$a=k$$ and $$0$$ otherwise, which is $$(e_a)_k$$. By the chain rule, the second has derivative $$e^{\theta_k}/\sum_be^{\theta_b}=\pit(k)$$. So $$\partial\log\pit(a)/\partial\theta_k=(e_a)_k-\pit(k)$$.
3. **Compare with SFT.** The SFT gradient on the logits is $$\pit-e_a$$ ([the gradient of SFT](sft#eq:ce-grad), "prediction minus target"), the same vector with the opposite sign.

</div>

For the SFT model $$\pit=(0.5,0.3,0.2)$$:

$$
e_A-\pit=(0.5,-0.3,-0.2),\quad e_B-\pit=(-0.5,0.7,-0.2),\quad e_C-\pit=(-0.5,-0.3,0.8).
$$

Moving the logits along $$e_A-\pit$$ raises A and lowers B and C in proportion to how much probability they hold.

{% include practice.html notebook="policy_gradient" exercise="1" functions="softmax, softmax_score" %}

## REINFORCE

Applying the [log-derivative trick](#lem:score) with $$z=\bm a$$ and $$f=R$$ gives the *policy gradient*

$$
\grad J(\theta)=\E_{\bm a\sim\pit(\cdot\given s_0)}\big[R(s_0,\bm a)\,\grad\log\pit(\bm a\given s_0)\big], \label{eq:pg}
$$

and the simplest algorithm that follows it, REINFORCE ([Williams 1992](#ref-williams1992)):

1.  Sample a response $$\bm a\sim\pit(\cdot\given s_0)$$.
2.  Score it to get $$R(s_0,\bm a)$$.
3.  Take a gradient step along $$R(s_0,\bm a)\,\grad\log\pit(\bm a\given s_0)$$.

Since $$\grad\log\pit(\bm a\given s_0)$$ is the SFT direction on $$\bm a$$, **REINFORCE is SFT on the model's own samples, with each sample weighted by its reward.** In code it is the SFT loss with a weight per sample: `loss = -(R * logp).mean()`, where `logp` is the summed log-probability of each response.

<div class="example" markdown="1">

**Example: REINFORCE on the running example**

Start from $$\pit=(0.5,0.3,0.2)$$ with the answer key's rewards $$R=(1,0,0)$$, so $$J=0.5$$.

-   If we sample A ($$50\%$$ of the time), the update direction is $$1\cdot(e_A-\pit)=(0.5,-0.3,-0.2)$$.
-   If we sample B or C, $$R=0$$, so the update is zero.

The average update is $$0.5\cdot(0.5,-0.3,-0.2)=(0.25,-0.15,-0.10)$$. Half the samples carry no signal at all: the wrong answers are never pushed down directly, only indirectly when A goes up. So REINFORCE alone does not yet learn from bad samples.

</div>

## When the reward is noisy

The answer key always gives A the same reward. Much real feedback is random: the same answer gets a thumbs-up from one user and not from the next.

<div class="example" markdown="1">

**Example: the noisy running example**

Show one of the three answers to a user, who gives a thumbs-up (reward $$1$$) or not (reward $$0$$). Suppose users like A $$70\%$$ of the time, B $$50\%$$ (its confident tone persuades some) and C $$20\%$$:

$$
\mu=(\mu_A,\mu_B,\mu_C)=(0.7,\ 0.5,\ 0.2),
$$

where $$\mu_a$$ is the *mean reward* of answer $$a$$. We do not know $$\mu$$; we see only the thumbs of the answers we show. The SFT policy $$(0.5,0.3,0.2)$$ earns, on average,

$$
J=\sum_a\pit(a)\,\mu_a=0.5(0.7)+0.3(0.5)+0.2(0.2)=0.54
$$

thumbs-up per answer.

</div>

A problem like this, with a few actions and a random reward for the one chosen, is called a *bandit*, and its actions are called *arms*, after a row of slot machines ("one-armed bandits") with different payout rates.

REINFORCE needs no change. Write $$r$$ for the reward actually seen. Given the answer $$a$$, it averages to $$\mu_a$$, so the update $$r\,\grad\log\pit(a)$$ still averages to the gradient of $$J=\sum_a\pit(a)\mu_a$$. What changes is the noise. One sample is a noisy estimate for two reasons: it shows only one answer, and the reward of that answer is itself random. B can get a thumbs-up while A does not, and that single update then favors the worse answer.

## The exact gradient for a softmax

To see where the noisy updates lead on average, use the closed form of the expected update for a softmax policy. With $$\mu_a$$ the mean reward of answer $$a$$ (for the answer key, $$\mu=R=(1,0,0)$$),

$$
\frac{\partial J}{\partial\theta_k}=\pit(k)\big(\mu_k-J(\theta)\big). \label{eq:softmax-exact}
$$

<div class="derivation" markdown="1">

**Step by step: the exact softmax gradient**

1. **Average the update over answers.** By [](#eq:pg) and [](#eq:softmax-score), $$\grad J=\sum_a\pit(a)\,\mu_a\,(e_a-\pit)$$.
2. **Take component $$k$$.** $$\sum_a\pit(a)\mu_a(e_a)_k=\pit(k)\mu_k$$, since only $$a=k$$ survives. The other part is $$\pit(k)\sum_a\pit(a)\mu_a=\pit(k)J$$.
3. **Subtract.** $$\partial J/\partial\theta_k=\pit(k)\mu_k-\pit(k)J=\pit(k)(\mu_k-J)$$.

</div>

The logit of answer $$k$$ rises exactly when $$k$$ beats the policy's own average, weighted by how often it is shown. With the answer key: $$(0.5\cdot0.5,\ 0.3\cdot(-0.5),\ 0.2\cdot(-0.5))=(0.25,-0.15,-0.10)$$, the average update of the example. On the noisy example, $$J=0.54$$ and the gradient is $$\big(0.5(0.16),\ 0.3(-0.04),\ 0.2(-0.34)\big)=(0.08,\ -0.012,\ -0.068)$$: B is slightly below average, so even B is pushed down a little.

{% include practice.html notebook="policy_gradient" exercise="2" functions="exact_gradient" %}

{% include practice.html notebook="policy_gradient" exercise="3" functions="reinforce_step" %}

<details markdown="1">
<summary>Show code</summary>

One REINFORCE run on the noisy example.

```python
rng = np.random.default_rng(0)
mu = np.array([0.7, 0.5, 0.2])          # thumbs-up rates
theta = np.log([0.5, 0.3, 0.2])         # start at the SFT policy
for step in range(2000):
    pi = np.exp(theta) / np.exp(theta).sum()
    a = rng.choice(3, p=pi)             # sample an answer
    r = float(rng.random() < mu[a])     # thumbs-up or not
    theta += 0.1 * r * (np.eye(3)[a] - pi)
print(np.round(pi, 2))
```

*Output:*

```
[0.99 0.01 0.  ]
```

</details>

After $$2{,}000$$ noisy thumbs, the policy shows A almost always, although no answer's mean was ever estimated.

<div class="keyidea" markdown="1">

**Key idea**

The policy gradient $$\E\big[R\,\grad\log\pit(\bm a\given s_0)\big]$$ needs only samples from the model and their rewards. It is SFT on the model's own samples, each weighted by its reward.

</div>

**The vanilla method.** REINFORCE: sample a response, score it, step along reward times the gradient of its log-probability.

**Its limits.** A bad sample with reward $$0$$ teaches nothing, and when every reward is positive every sampled answer is pushed up, good or bad. The estimate is also noisy. The next page fixes all of this with one subtraction, a baseline. Further reading: [Williams (1992)](#ref-williams1992); [Sutton and Barto (2018), chapter 13](#ref-sutton2018).

## References

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}

Williams, Ronald J. 1992. "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning." *Machine Learning* 8: 229–56.
{: #ref-williams1992 .csl-entry}
