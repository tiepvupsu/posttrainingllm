---
layout: "section"
lang: "en"
title: "Natural gradient and TRPO"
slug: "trpo"
permalink: "/trpo"
---

[The surrogate](step-size#eq:surrogate) is trustworthy only within a small KL of the current policy. This page measures step size with the KL divergence and solves the resulting problem exactly. Language-model training does not use the result, but PPO is its simplification.

## KL as a ruler

For a small parameter change $$d$$, the KL divergence between the old and new policies is approximately quadratic:

$$
\KL\big(\pit(\cdot\given s)\,\Vert\,\pi_{\theta+d}(\cdot\given s)\big)\approx\tfrac12\,d^\top F(\theta)\,d,
\qquad F(\theta)=\E_{a\sim\pit}\big[\grad\log\pit(a\given s)\,\grad\log\pit(a\given s)^\top\big]. \label{eq:kl-fisher}
$$

$$F$$ is the *Fisher information matrix*. In practice it is averaged over the states in the batch.

<div class="derivation" markdown="1">

**Step by step: the KL is quadratic, with the Fisher matrix**

1. **Write the KL.** $$\KL(\pit\Vert\pi_{\theta+d})=\E_{a\sim\pit}\big[\log\pit(a)-\log\pi_{\theta+d}(a)\big]$$ (dropping $$s$$).
2. **Expand $$\log\pi_{\theta+d}$$ to second order.** $$\log\pi_{\theta+d}(a)\approx\log\pit(a)+d^\top\grad\log\pit(a)+\tfrac12d^\top H(a)d$$, with $$H(a)$$ the Hessian of $$\log\pit(a)$$.
3. **Substitute.** $$\KL\approx-d^\top\E[\grad\log\pit(a)]-\tfrac12d^\top\E[H(a)]\,d$$.
4. **The first term is zero.** The score [averages to zero](pg-baselines#lem:zero-mean).
5. **The expected Hessian is $$-F$$.** Differentiate $$\sum_a\pit(a)\grad\log\pit(a)=0$$ once more: $$\sum_a\pit(a)\big(\grad\log\pit\,\grad\log\pit^\top+H(a)\big)=0$$, so $$\E[H]=-\E[\grad\log\pit\,\grad\log\pit^\top]=-F$$. Hence $$\KL\approx\tfrac12d^\top Fd$$.

</div>

$$F$$ is a ruler for parameter space that says how much each direction changes the policy's behavior: a direction in which $$\log\pit$$ moves a lot for likely actions counts as a big step.

## The natural policy gradient

Ask for the best step within a fixed KL budget $$\delta$$:

$$
\max_d\ g^\top d\quad\text{subject to}\quad\tfrac12\,d^\top Fd\le\delta,
$$

where $$g$$ is the policy gradient (the surrogate's gradient at the current policy).

<div class="derivation" markdown="1">

**Step by step: the natural gradient step**

1. **Lagrangian.** $$\mathcal L(d,\nu)=g^\top d-\nu\big(\tfrac12d^\top Fd-\delta\big)$$ with $$\nu\ge0$$.
2. **Stationarity.** $$\nabla_d\mathcal L=g-\nu Fd=0$$, so $$d=\frac1\nu F^{-1}g$$. The direction is $$F^{-1}g$$, the *natural gradient* ([Kakade 2001](#ref-kakade2001npg)).
3. **Step length.** The constraint is active at the optimum (a longer step along this direction always increases $$g^\top d$$), so $$\frac12\frac1{\nu^2}g^\top F^{-1}g=\delta$$. Solving for $$\nu$$:

    $$
    d^\star=\sqrt{\frac{2\delta}{g^\top F^{-1}g}}\;F^{-1}g . \label{eq:npg}
    $$

</div>

The step length now adapts by itself: where the policy is sensitive, the same KL budget buys a short step; where it is flat, a long one. The parameterization also stops mattering, to first order: reparameterizing the policy changes $$g$$ and $$F$$ together, and $$F^{-1}g$$ describes the same change in the policy.

## Vanilla and natural gradient on the running example

<div class="example" markdown="1">

**Example: a gradient that does not vanish**

Softmax policy over A, B, C with rewards $$\mu=(1,0,0)$$ and $$J=\sum_a\pi(a)\mu_a$$. With respect to the logits:

-   **The vanilla gradient** is $$g_a=\pi(a)\,(\mu_a-J)$$ ([exact softmax gradient](policy-gradient#eq:softmax-exact)).
-   **The Fisher matrix** is $$F=\mathrm{diag}(\pi)-\pi\pi^\top$$: the average of $$(e_a-\pi)(e_a-\pi)^\top$$.
-   **The natural gradient.** $$F(\mu-J)=\pi\odot(\mu-J)-\pi\,\pi^\top(\mu-J)=g$$, because $$\pi^\top(\mu-J)=J-J=0$$. So $$F^{-1}g=\mu-J$$, up to adding the same constant to every logit, which does not change the policy. Centered, it is the same at every policy: $$(0.67,-0.33,-0.33)$$.

**At $$\pi=(0.5,0.3,0.2)$$**, $$J=0.5$$: the vanilla gradient is $$(0.25,-0.15,-0.10)$$.

**At $$\pi=(0.05,0.9,0.05)$$**, a policy stuck on the wrong answer B, $$J=0.05$$: the vanilla gradient is $$(0.048,-0.045,-0.003)$$, five times smaller, because every entry is scaled by $$\pi(a)$$ and A is rare. The natural gradient is unchanged. It does not slow down when the policy becomes nearly deterministic, which is exactly where the vanilla gradient stalls.

</div>

*In code:*

```python
mu = np.array([1.0, 0.0, 0.0])      # rewards of A, B, C
for pi in [np.array([0.5, 0.3, 0.2]),
           np.array([0.05, 0.9, 0.05])]:
    J = pi @ mu
    g = pi * (mu - J)                    # vanilla gradient
    F = np.diag(pi) - np.outer(pi, pi)   # Fisher, logits
    nat = np.linalg.pinv(F) @ g          # natural gradient
    print(f"pi = {pi}")
    print(f"  vanilla {g}")
    print(f"  natural {nat}")
```

*Output:*

```
pi = [0.5 0.3 0.2]
  vanilla [ 0.25 -0.15 -0.1 ]
  natural [ 0.667 -0.333 -0.333]
pi = [0.05 0.9  0.05]
  vanilla [ 0.048 -0.045 -0.003]
  natural [ 0.667 -0.333 -0.333]
```

($$F$$ is singular because adding a constant to all logits does nothing; the pseudo-inverse picks the centered solution.)

## TRPO

For a network with millions of parameters, $$F$$ cannot be formed, let alone inverted. TRPO ([Schulman and others 2015](#ref-schulman2015trpo)) makes [](#eq:npg) practical with three pieces.

1.  **Conjugate gradient.** Solve $$Fx=g$$ iteratively, using only products $$Fv$$. Each product is a Hessian–vector product of the KL, computed by automatic differentiation at the cost of about two backward passes. About ten iterations are enough.
2.  **Step to the KL budget.** Scale $$x$$ as in [](#eq:npg), with $$\delta$$ around $$0.01$$.
3.  **Line search.** The quadratic approximation may be off, so try the step and halve it until the surrogate actually improves and the measured average KL over the batch is at most $$\delta$$.

<div class="keyidea" markdown="1">

**Key idea**

Measured in KL, the best step is along the natural gradient $$F^{-1}g$$. It adapts its length to how sensitive the policy is, and it does not stall when the policy is nearly deterministic.

</div>

**The vanilla method.** TRPO: natural gradient by conjugate gradient, scaled to a KL budget, with a line search.

**Its limits.** Each update needs conjugate gradient on the whole batch and a line search. It does not combine easily with minibatches and Adam, and it is awkward when the policy and critic share parameters. With billions of parameters it is not used. [PPO](ppo-clip) keeps the trust region and drops the second-order machinery.

## References

Kakade, Sham. 2001. "A Natural Policy Gradient." In *Advances in Neural Information Processing Systems*.
{: #ref-kakade2001npg .csl-entry}

Schulman, John, Sergey Levine, Pieter Abbeel, Michael Jordan, and Philipp Moritz. 2015. "Trust Region Policy Optimization." In *International Conference on Machine Learning*.
{: #ref-schulman2015trpo .csl-entry}
