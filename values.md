---
layout: "section"
lang: "en"
title: "Value functions and advantages"
slug: "values"
permalink: "/values"
---

[The return](return) scores a whole episode. To give credit step by step, we need to score a state partway through: "how good is it to be *here*?" That is a value. This page defines values and advantages, and shows how advantages split a response's credit among its tokens.

## Three definitions

For a policy $$\pi$$:

$$
\begin{aligned}
V^\pi(s)&=\E_{\tau\sim\pi}\big[R(\tau)\given s_0=s\big] &&\text{(state value)},\\
Q^\pi(s,a)&=\E_{\tau\sim\pi}\big[R(\tau)\given s_0=s,a_0=a\big] &&\text{(action value)},\\
A^\pi(s,a)&=Q^\pi(s,a)-V^\pi(s) &&\text{(advantage)}.
\end{aligned}
$$

-   $$V^\pi(s)$$ is the expected return if we start in $$s$$ and follow $$\pi$$.
-   $$Q^\pi(s,a)$$ is the same, but the first action is fixed to $$a$$.
-   $$A^\pi(s,a)$$ is how much better $$a$$ is than the policy's average behavior in $$s$$.

These do not depend on the time at which $$s$$ is visited, so $$V^\pi(s_t)=\E[\hat R_t\given s_t]$$ and $$Q^\pi(s_t,a_t)=\E[\hat R_t\given s_t,a_t]$$, with $$\hat R_t$$ the [reward-to-go](return#eq:rtg). Three identities are used constantly:

$$
V^\pi(s)=\E_{a\sim\pi(\cdot\given s)}[Q^\pi(s,a)],\qquad
\E_{a\sim\pi(\cdot\given s)}[A^\pi(s,a)]=0,\qquad
J(\pi)=\E_{s_0\sim\rho_0}[V^\pi(s_0)]. \label{eq:vq}
$$

The first says the state value averages the action values over the policy's choices; the second follows by subtracting $$V^\pi(s)$$ from both sides; the third says the objective is the value of the starting state, averaged.

The advantage is what policy gradients are built on: raise the probability of actions with positive advantage, lower it for negative. In Part I, the weight $$R-b$$ with $$b$$ the [mean reward](pg-baselines) was a one-step advantage for a whole response.

## Credit per token

<div class="example" markdown="1">

**Example: per-token credit on the discount prompt**

Write the answer as two decisions. After the prompt $$s_0$$, the model first chooses a method: "divide" (probability $$0.6$$) or "multiply" ($$0.4$$). After "divide" it writes the right answer "$25" with probability $$5/6$$ and slips to "$24" with probability $$1/6$$. After "multiply" it always writes "$24". The reward is $$1$$ for "$25" and $$0$$ otherwise. The overall accuracy is $$0.6\times\frac56=0.5$$, as in the running example.

**Values.** $$V(s_0)=0.5$$. After "divide", $$V=\frac56=0.833$$; after "multiply", $$V=0$$.

**Advantages of the first decision.** $$Q(s_0,\text{divide})=0.833$$ and $$Q(s_0,\text{multiply})=0$$, so $$A(s_0,\text{divide})=+0.33$$ and $$A(s_0,\text{multiply})=-0.5$$.

**Advantages of the second decision, after "divide".** $$A(\text{\$25})=1-0.833=+0.17$$ and $$A(\text{\$24})=0-0.833=-0.83$$.

Both sets average to zero under the policy, as [](#eq:vq) requires: $$0.6(0.33)+0.4(-0.5)=0$$ and $$\frac56(0.17)+\frac16(-0.83)=0$$.

Now compare with the one-reward-per-response view. Take the response "divide ... $24": a good method with an arithmetic slip. With a baseline of $$0.5$$, *every* token of it gets weight $$0-0.5=-0.5$$, so the good decision "divide" is pushed down along with the slip. Per-token advantages put the blame where it belongs: "divide" gets $$+0.33$$ and the slip gets $$-0.83$$. They add up to $$-0.5$$, the response-level weight: the per-token advantages *split* the response's credit instead of copying it to each token.

</div>

*In code:*

```python
# V at the prompt s0 and after "divide" (d)
V = {"s0": 0.5, "d": 5/6}
def advantages(path, R):    # states visited, final reward
    vals = [V[s] for s in path] + [R]   # V(s_T) = R
    return np.diff(vals)                # A_t = V(s_t+1) - V(s_t)
for name, path, R in [("divide, $25", ["s0", "d"], 1.0),
                      ("divide, $24", ["s0", "d"], 0.0)]:
    A = advantages(path, R)
    print(f"{name}: A={A.round(2)} sum={A.sum():+.2f}")
```

*Output:*

```
divide, $25: A=[0.33 0.17] sum=+0.50
divide, $24: A=[ 0.33 -0.83] sum=-0.50
```

## Advantages telescope

The splitting holds in general for writing a response, where $$\gamma=1$$, the transition appends the token, and the only reward $$R$$ arrives at the end. Then

$$
A^\pi(s_t,a_t)=V^\pi(s_{t+1})-V^\pi(s_t),\qquad\sum_{t=0}^{T-1}A^\pi(s_t,a_t)=R-V^\pi(s_0), \label{eq:token-adv}
$$

with $$V^\pi(s_T)=R$$ at the end.

<div class="derivation" markdown="1">

**Step by step: per-token advantages add up to the response's advantage**

1. **The action fixes the next state.** Taking $$a_t$$ in $$s_t$$ leads to $$s_{t+1}=(s_t,a_t)$$ for certain, and there is no reward before the end, so $$Q^\pi(s_t,a_t)=V^\pi(s_{t+1})$$.
2. **Subtract the value.** $$A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)=V^\pi(s_{t+1})-V^\pi(s_t)$$.
3. **Sum over the response.** Every intermediate value appears once with each sign and cancels: $$\sum_t\big(V^\pi(s_{t+1})-V^\pi(s_t)\big)=V^\pi(s_T)-V^\pi(s_0)=R-V^\pi(s_0)$$.

</div>

The right-hand side is the response-level advantage of Part I with the ideal baseline $$V^\pi(s_0)$$: the expected reward for the prompt.

## Actor and critic

To use per-token advantages we need $$V^\pi$$ at every prefix, and for a real model it cannot be computed exactly. It must be learned by a second network $$V_\psi$$, the [critic](rlvr-limits#what-a-critic-is): the policy (the *actor*) acts, the critic predicts how well things will go from here, and each action is judged by how much it changed that prediction. GRPO and RLOO skip the critic and accept one advantage per response.

<div class="keyidea" markdown="1">

**Key idea**

$$V^\pi(s)$$ is the expected return from $$s$$; the advantage $$A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$$ is how much better $$a$$ is than average. With a reward only at the end, per-token advantages are differences of consecutive values, and they add up to the response's advantage.

</div>

**Its limits.** Values must be learned, and waiting for the end of every response to learn them is slow and noisy. The next page shows that values satisfy a one-step equation, so they can be learned from one step at a time.
