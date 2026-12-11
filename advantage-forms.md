---
layout: "section"
lang: "en"
title: "All weights aim at the advantage"
slug: "advantage-forms"
permalink: "/advantage-forms"
---

[Reward-to-go](reward-to-go) and [state baselines](state-baselines) are two choices of weight for the score. This page lists all the standard choices and shows they share one target: the [advantage](values).

## One shape, many weights

All the estimators so far have the shape

$$
\grad J(\pit)=\E_{\tau\sim\pit}\Big[\sum_{t=0}^{T-1}\grad\log\pit(a_t\given s_t)\,\Phi_t\Big]. \label{eq:pg-general}
$$

These choices of the weight $$\Phi_t$$ all give the same expectation and differ only in variance:

| $$\Phi_t$$                                     | name                                       |
|:-----------------------------------------------|:-------------------------------------------|
| $$R(\tau)$$                                    | [basic](pg-derive#thm:pg)                  |
| $$\hat R_t$$                                   | [reward-to-go](reward-to-go#thm:rtg)       |
| $$\hat R_t-b(s_t)$$                            | [reward-to-go with baseline](state-baselines#eq:pg-baseline) |
| $$Q^{\pi}(s_t,a_t)$$                           | action value                               |
| $$A^{\pi}(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)$$ | advantage                                  |

Here $$Q^\pi(s,a)$$ is the expected return after taking $$a$$ in $$s$$ and following $$\pi$$, and $$V^\pi(s)$$ its average over $$a\sim\pi$$ ([values](values)).

<div class="theorem theorem-proposition" id="prop:q-form" markdown="1">

**Proposition (Q and advantage forms)**

[](#eq:pg-general) holds with $$\Phi_t=Q^\pi(s_t,a_t)$$ and with $$\Phi_t=A^\pi(s_t,a_t)$$.

</div>
<div class="derivation" markdown="1">

**Step by step: the Q and advantage forms**

1. **Start from reward-to-go.** $$\grad J=\E\big[\sum_t\grad\log\pit(a_t\given s_t)\,\hat R_t\big]$$.
2. **Average the future first.** Condition each term on the history up to $$a_t$$. The score is fixed by it, and by the Markov property the future after $$(s_t,a_t)$$ depends on the past only through them, so $$\E[\hat R_t\given h_t,a_t]=Q^\pi(s_t,a_t)$$.
3. **Tower property.** $$\E[\grad\log\pit(a_t\given s_t)\hat R_t]=\E[\grad\log\pit(a_t\given s_t)\,Q^\pi(s_t,a_t)]$$. This is the Q form.
4. **Subtract the value.** $$V^\pi(s_t)$$ is a function of the state, so [EGLP at a state](pg-eglp#lem:eglp-state) lets us subtract it. This is the advantage form.

</div>

This is the first place the Markov property is needed.

## The weights on one response

<div class="example" markdown="1">

**Example: six weights on "divide, $24"**

Use the two-decision discount prompt ([running example](values#credit-per-token)). The values are $$V(s_0)=0.5$$ and $$V(\text{after divide})=0.833$$; $$Q(s_0,\text{divide})=0.833$$ and $$Q(\text{after divide},\text{\$24})=0$$. Take the failed response "divide, $24" (reward $$0$$) and list each weight for its two tokens:

| $$\Phi_t$$                           |  "divide"  |   "$24"    |
|:-------------------------------------|:----------:|:----------:|
| $$R(\tau)$$                          |   $$0$$    |   $$0$$    |
| $$\hat R_t$$                         |   $$0$$    |   $$0$$    |
| $$\hat R_t-0.5$$ (constant baseline) |  $$-0.5$$  |  $$-0.5$$  |
| $$\hat R_t-V(s_t)$$                  |  $$-0.5$$  | $$-0.833$$ |
| $$Q^\pi(s_t,a_t)$$                   | $$0.833$$  |   $$0$$    |
| $$A^\pi(s_t,a_t)$$                   | $$+0.333$$ | $$-0.833$$ |

-   **Only the advantage credits the good decision** "divide" and blames the slip.
-   **$$\hat R_t-V(s_t)$$ is a one-sample estimate of it.** For "divide", averaged over what follows, $$\E[\hat R_0]-0.5=0.833-0.5=0.333$$; this one sample happened to fail.
-   **With one reward at the end**, $$R(\tau)$$ and $$\hat R_t$$ coincide; reward-to-go matters only when rewards arrive along the way.

</div>

*In code:*

```python
V = {"s0": 0.5, "d": 5/6}          # values at the prompt and after "divide"
Q = {"divide": 5/6, "$24": 0.0}    # action values on this path
R, Rhat = 0.0, [0.0, 0.0]          # "divide, $24": reward 0 at the end
rows = {
    "R(tau)":        [R, R],
    "Rhat":          Rhat,
    "Rhat - 0.5":    [r - 0.5 for r in Rhat],
    "Rhat - V(s_t)": [Rhat[0] - V["s0"], Rhat[1] - V["d"]],
    "Q(s_t,a_t)":    [Q["divide"], Q["$24"]],
    "A(s_t,a_t)":    [Q["divide"] - V["s0"], Q["$24"] - V["d"]],
}
for name, w in rows.items():
    print(f"{name:14s} divide {w[0]:+.3f}   $24 {w[1]:+.3f}")
```

*Output:*

```
R(tau)         divide +0.000   $24 +0.000
Rhat           divide +0.000   $24 +0.000
Rhat - 0.5     divide -0.500   $24 -0.500
Rhat - V(s_t)  divide -0.500   $24 -0.833
Q(s_t,a_t)     divide +0.833   $24 +0.000
A(s_t,a_t)     divide +0.333   $24 -0.833
```

<div class="keyidea" markdown="1">

**Key idea**

Every valid weight has the same expected gradient as the advantage $$A^\pi(s_t,a_t)$$. Policy-gradient algorithms differ mainly in how they *estimate* the advantage.

</div>

**Where the methods sit.** $$Q^\pi$$ and $$A^\pi$$ are unknown, so they are estimated:

-   REINFORCE uses $$\hat R_t-V_\psi(s_t)$$: one sampled future minus a learned value.
-   Actor–critic methods and GAE replace the sampled future by the critic's prediction, trading a little bias for much less noise (next chapter).
-   [GRPO and RLOO](grpo) use the other samples for the same prompt, and give every token of a response the same weight.

**Its limits.** The exact advantage needs $$Q^\pi$$, which is as hard to learn as the policy is to improve. Every estimate trades bias against variance.
