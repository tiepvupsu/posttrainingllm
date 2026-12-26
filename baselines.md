---
layout: "section"
lang: "en"
title: "Baselines"
slug: "baselines"
permalink: "/baselines"
---

[REINFORCE](policy-gradient#reinforce) has three limits: with rewards of $$0$$ and $$1$$ it learns nothing from a bad sample, with all-positive rewards it pushes every sampled answer up, and its one-sample updates [scatter widely](policy-gradient#reinforce) around the true gradient, even with an exact checker. A *baseline*, a constant subtracted from the reward, eases all three.

## Better or worse than average

A reward on its own does not say whether an answer is good. A reward of $$0.6$$ is good news if the model usually gets $$0.3$$, and bad news if it usually gets $$0.9$$. So compare each reward with the average, and let the *difference* scale the step:

-   **Above average:** a step forward. The answer becomes more likely.
-   **Below average:** a step backward. The answer becomes less likely.
-   **Exactly average:** no step. The sample brought no news.

On the running example the average reward is $$0.5$$, so a sampled A gets weight $$1-0.5=0.5$$, and a sampled B or C gets $$0-0.5=-0.5$$. A wrong answer is now pushed down directly instead of being ignored.

But is the update still correct after we change every reward?

## An unbiased estimate with less noise

Subtracting a constant $$b$$ from the reward gives the one-sample gradient estimate

$$
\hat g_b=(R-b)\,\grad\log\pit(a),
$$

where $$a$$ is the sampled answer and $$R$$ its reward. We want two things from it:

1.  **It is right on average:** $$\E[\hat g_b]=\grad J$$, whatever $$b$$ is.
2.  **Single estimates stay close to that average.** We measure their scatter by the *total variance*, the sum of the variances of the components: $$\E\|\hat g_b-\grad J\|^2$$.

The next section shows that the first holds for every constant $$b$$. That leaves us free to choose $$b$$ for the second.

## The zero-mean score

A baseline changes the average update by $$-b\,\E[\grad\log\pit(a)]$$, and this expectation is zero.

<div class="theorem theorem-lemma" id="lem:zero-mean" markdown="1">

**Lemma (Expected grad-log-prob)**

For any distribution $$p_\theta$$, the score has mean zero:

$$
\E_{z\sim p_\theta}[\grad\log p_\theta(z)]=0.
$$

So for any $$b$$ that does not depend on the sample, $$\E\big[(R-b)\,\grad\log p_\theta(z)\big]=\E\big[R\,\grad\log p_\theta(z)\big]$$.

</div>
<div class="derivation" markdown="1">

**Step by step: why the score averages to zero**

1. **Write the expectation as a sum.** Since $$\grad\log p_\theta(z)=\grad p_\theta(z)/p_\theta(z)$$, and the probabilities add up to $$1$$ for every $$\theta$$,

   $$
   \begin{aligned}
   \E_{z\sim p_\theta}[\grad\log p_\theta(z)]&=\sum_zp_\theta(z)\,\frac{\grad p_\theta(z)}{p_\theta(z)}=\sum_z\grad p_\theta(z)\\
   &=\grad\sum_zp_\theta(z)=\grad1=0.
   \end{aligned}
   $$

2. **Apply it to the baseline term.** $$b$$ is a constant, so it comes out of the expectation:

   $$
   \E\big[(R-b)\,\grad\log p_\theta\big]=\E\big[R\,\grad\log p_\theta\big]-b\cdot0.
   $$

</div>

This works because $$b$$ is a constant. For a general $$f(z)$$, the average $$\sum_zp_\theta(z)f(z)$$ still changes with $$\theta$$ through the probabilities, even if $$f$$ itself does not.

## Noise reduction

The average update stays the same, but single updates change a lot.

<div class="example" markdown="1">

**Example: three baselines on the running example**

Each sampled answer gives one gradient estimate $$(R-b)(e_a-\pit)$$, with $$R=(1,0,0)$$ and $$\pit=(0.5,0.3,0.2)$$. With $$b=0$$ it is $$(0.5,-0.3,-0.2)$$ when A is sampled and $$(0,0,0)$$ otherwise. With $$b=0.5$$ it is $$(0.25,-0.15,-0.10)$$ for A, $$(0.25,-0.35,0.10)$$ for B and $$(0.25,0.15,-0.40)$$ for C, so a sampled B or C now lowers its own logit. All choices average to the true gradient $$(0.25,-0.15,-0.10)$$, but their total variances differ:

| baseline    | total variance | note |
|:------------|:--------------:|:-----|
| $$b=0$$     | $$0.095$$ | rejection-sampling weights |
| $$b=0.5=J$$ | $$0.060$$ | the average reward |
| $$b=0.31$$  | $$0.037$$ | the best constant, derived below |

With $$b=0.5$$, the first component is $$0.25$$ whatever is sampled: the estimate of A's direction has no noise at all.

</div>

{% include practice.html notebook="policy_gradient" exercise="5" functions="gradient_estimates, total_variance" %}

<details markdown="1">
<summary>Show code</summary>

```python
pi = np.array([0.5, 0.3, 0.2]); R = np.array([1., 0, 0])
score = np.eye(3) - pi           # row a: e_a - pi
for b in [0.0, 0.5, 0.31]:
    g = (R - b)[:, None] * score # one estimate per answer
    mean = pi @ g                # average over a ~ pi
    var = (pi @ (g - mean)**2).sum()
    print(f"b={b:.2f} mean={mean} total var={var:.3f}")
```

*Output:*

```
b=0.00 mean=[ 0.25 -0.15 -0.1 ] total var=0.095
b=0.50 mean=[ 0.25 -0.15 -0.1 ] total var=0.060
b=0.31 mean=[ 0.25 -0.15 -0.1 ] total var=0.037
```

</details>

The effect is largest when all rewards share a big constant. Add $$10$$ to every reward above: the true gradient is the same, but without a baseline the total variance jumps from $$0.095$$ to $$65.9$$, while with the mean reward as the baseline it stays at $$0.060$$.

## The best constant baseline

Which constant gives the least noise? The mean of $$\hat g_b$$ does not depend on $$b$$, so minimizing its total variance is the same as minimizing its second moment $$\E\|\hat g_b\|^2$$.

<div class="theorem theorem-proposition" id="prop:bstar" markdown="1">

**Proposition (Optimal constant baseline)**

Write $$\psi(a)=\grad\log\pit(a)$$. The total variance of $$\hat g_b$$ is a convex quadratic in $$b$$, minimized at

$$
b^\star=\frac{\E[\,R\,\|\psi(a)\|^2\,]}{\E[\,\|\psi(a)\|^2\,]}. \label{eq:bstar}
$$

</div>
<div class="derivation" markdown="1">

**Step by step: the best baseline**

1. **Write the second moment.** It is a quadratic in $$b$$:

   $$
   \E\|\hat g_b\|^2=\E\big[(R-b)^2\|\psi(a)\|^2\big].
   $$

2. **Differentiate.**

   $$
   \frac{d}{db}\,\E\|\hat g_b\|^2=-2\,\E\big[(R-b)\|\psi(a)\|^2\big].
   $$

3. **Set it to zero.**

   $$
   \E\big[R\|\psi\|^2\big]=b\,\E\big[\|\psi\|^2\big],
   $$

   which gives [](#eq:bstar). The second derivative $$2\E\|\psi\|^2$$ is positive, so this is a minimum.

</div>

$$b^\star$$ is an average reward, weighted by the squared length of each answer's score. On the running example $$\|e_a-\pit\|^2$$ is $$0.38$$ for A, $$0.78$$ for B and $$0.98$$ for C, so

$$
b^\star=\frac{0.5(0.38)(1)}{0.5(0.38)+0.3(0.78)+0.2(0.98)}=\frac{0.19}{0.62}=0.31,
$$

the value in the table. It is below $$J=0.5$$ because the rarely sampled wrong answers have longer scores and so count more. When $$\|\psi(a)\|^2$$ is about the same for every answer, the weights cancel and $$b^\star\approx\E[R]=J$$, the mean reward, which is why "subtract the mean reward" is the default. It is also cheaper: $$b^\star$$ needs the squared length of each sample's own gradient, which a batched backward pass does not provide, while the mean needs only the rewards.

{% include practice.html notebook="policy_gradient" exercise="6" functions="optimal_baseline" %}

## REINFORCE with a baseline

The mean reward is close to the best constant, but we do not know it in advance. So estimate it along the way, with the average of the rewards seen so far:

1.  Sample an answer $$a\sim\pit$$ and observe its reward $$r$$.
2.  Update the weights: $$\theta\gets\theta+\eta\,(r-b)\,\grad\log\pit(a)$$.
3.  Update $$b$$ to include $$r$$ in the average.

The order matters: $$b$$ must not depend on the current sample, so $$r$$ enters the average only after the step. For a softmax over a few answers, the [softmax score](policy-gradient#eq:softmax-score) turns step 2 into

$$
\theta\gets\theta+\eta\,(r-b)\,(e_a-\pit). \label{eq:gradient-bandit}
$$

On a [bandit](policy-gradient#when-the-reward-is-noisy) this is called the *gradient bandit algorithm* ([Sutton and Barto 2018, sec. 2.8](#ref-sutton2018)).

Over a whole run the difference is larger than the variance suggests. On the [noisy example](policy-gradient#when-the-reward-is-noisy) with every reward shifted by $$+10$$, $$55\%$$ of REINFORCE runs without a baseline end on a wrong answer after $$1{,}000$$ steps; with the running-mean baseline, none do. Every sample earns about $$10$$, so each update pushes up whichever answer was sampled: a few lucky samples make a wrong answer likely, it is then sampled more and pushed further, and once $$\pit(A)$$ is near $$0$$, A's part of the true gradient, $$\pit(A)(\mu_A-J)$$ ([the exact gradient](policy-gradient#eq:softmax-exact)), is too small to recover. This is *lock-in*.

**The limits of a constant baseline.** The running mean lags behind: it averages rewards from older, worse policies. And a single constant cannot fit prompts of different difficulty ([Policy Gradient over Many Prompts](many-prompts) gives each prompt its own). And the policy gradient still explores only by sampling: an answer the model never draws is never pushed up. The [next page](exploration) asks how much that costs.

## References

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}
