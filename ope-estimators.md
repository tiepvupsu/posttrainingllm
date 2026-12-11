---
layout: "section"
lang: "en"
title: "Better estimators from logged data"
slug: "ope-estimators"
permalink: "/ope-estimators"
---

[Asynchronous RL](async-rl) and [truncated weights](truncated-is) correct samples from one policy for use with another. *Off-policy evaluation* (estimating a new policy's value from data logged by an old one) has studied this problem for a long time. Its estimators, and their failure modes, map almost one to one onto off-policy RL for language models.

## Three estimators

Logged data has $$n$$ rounds $$(s_i,a_i,r_i)$$, with the behavior policy's probability $$\pi_b(a_i\given s_i)$$ recorded for each. We want the value of a new policy $$\pi$$. Write $$\rho_i=\pi(a_i\given s_i)/\pi_b(a_i\given s_i)$$.

1.  **IPS** ([inverse propensity scoring](many-prompts#eq:ips)): $$\hat J_{\text{IPS}}=\frac1n\sum_i\rho_ir_i$$. Unbiased; high variance when some $$\rho_i$$ are large.

2.  **Self-normalized IPS** ([Swaminathan and Joachims 2015](#ref-swaminathan2015)): divide by the sum of the weights instead of by $$n$$,

    $$
    \hat J_{\text{SNIPS}}=\frac{\sum_i\rho_ir_i}{\sum_i\rho_i}. \label{eq:snips}
    $$

    It is a weighted average of the observed rewards, so it always lies in their range. It is slightly biased, and usually much less variable.

3.  **Doubly robust** ([Dudík, Langford, and Li 2011](#ref-dudik2011)): start from a model $$\hat r(s,a)$$ of the mean reward, and correct its error with importance weights,

    $$
    \hat J_{\text{DR}}=\frac1n\sum_i\Big[\sum_a\pi(a\given s_i)\,\hat r(s_i,a)+\rho_i\big(r_i-\hat r(s_i,a_i)\big)\Big]. \label{eq:dr}
    $$

    The first term is the model's prediction for the new policy; the second corrects it with weighted residuals. It is unbiased if either the logged probabilities or the reward model are correct, and its variance is small when the reward model is good, because the weights multiply only the residual $$r_i-\hat r$$.

<div class="example" markdown="1">

**Example: a lucky log**

The behavior policy chooses action 1 with probability $$0.8$$ and action 2 with $$0.2$$; the new policy would choose them with $$0.2$$ and $$0.8$$. So action-1 rounds get weight $$0.25$$ and action-2 rounds weight $$4$$. The true success rates are $$0.3$$ and $$0.5$$, so the new policy's value is $$0.2(0.3)+0.8(0.5)=0.46$$. Ten logged rounds: seven of action 1 with two successes, three of action 2 with three successes (a lucky log).

**IPS.** $$(2\times0.25+3\times4)/10=12.5/10=1.25$$. A success rate above $$1$$ is impossible.

**SNIPS.** The weights sum to $$7\times0.25+3\times4=13.75$$, so $$12.5/13.75=0.91$$. Still too high, because the log was lucky, but a valid rate.

**DR** with a reward model that predicts $$(0.3,0.5)$$.

-   The model part is $$0.2(0.3)+0.8(0.5)=0.46$$ for every round.
-   The residuals are $$0.7$$ for the two action-1 successes, $$-0.3$$ for the five action-1 failures, and $$0.5$$ for the three action-2 successes.
-   The correction is $$\frac1{10}\big(0.25(2\times0.7-5\times0.3)+4(3\times0.5)\big)=\frac1{10}(-0.025+6)=0.60$$, so $$\hat J_{\text{DR}}=0.46+0.60=1.06$$.

DR is no help here, because the luck is in the action-2 rounds and those carry weight $$4$$. It helps when the reward model, not the weights, explains most of the variation. No estimator recovers from three heavily weighted rounds; more data does.

</div>

*In code:*

```python
w = {1: 0.2 / 0.8, 2: 0.8 / 0.2}           # importance weights pi / pi_b
rhat = {1: 0.3, 2: 0.5}                     # reward model per action
pi_new = {1: 0.2, 2: 0.8}
log = [(1, 1)] * 2 + [(1, 0)] * 5 + [(2, 1)] * 3   # (action, reward)
rho = np.array([w[a] for a, r in log])
r = np.array([r for a, r in log], float)
dm = sum(pi_new[a] * rhat[a] for a in (1, 2))      # model part
res = r - np.array([rhat[a] for a, _ in log])      # residuals
print(f"IPS   {np.mean(rho * r):.2f}")
print(f"SNIPS {np.sum(rho * r) / np.sum(rho):.2f}")
print(f"DR    {dm + np.mean(rho * res):.2f}")
```

*Output:*

```
IPS   1.25
SNIPS 0.91
DR    1.06
```

## What transfers

| In off-policy evaluation | In RL for language models |
|:--|:--|
| record the behavior policy's probability of each logged action | keep the sampler's per-token log-probabilities $$\log\pi_b(a_t\given s_t)$$ ([engine mismatch](truncated-is#engine-mismatch)) |
| check support: the new policy may only choose actions the behavior policy could have chosen | sample at temperature $$1$$ without top-$$p$$; RL cannot raise what the sampler never produces |
| clip or cap the weights | [truncated weights](truncated-is#eq:truncated-is); [PPO's clip](ppo-clip#eq:ppo-clip) |
| self-normalize | normalize advantages within a batch or a group ([PPO details](ppo-details), [GRPO](grpo)) |
| doubly robust: a reward model plus weighted residuals | a [critic](critic-targets) as a baseline: the weights multiply only $$\hat A=R-V$$ |
| never trust an estimate far from the behavior policy | keep $$\pi$$ close to $$\pi_b$$: little lag, a [KL penalty](kl-objective), a [trust region](step-size) |

One difference matters. In evaluation the behavior policy is fixed and the estimate is computed once. In RL the target policy moves every step and the estimate feeds the next update, so an error compounds: an over-weighted sample changes the policy, which changes the next batch. That is why RL relies on keeping $$\pi$$ close to $$\pi_b$$ more than on clever estimators.

<div class="keyidea" markdown="1">

**Key idea**

Off-policy corrections work only near the behavior policy. Off-policy evaluation records probabilities, checks support, caps weights, self-normalizes and subtracts a model of the reward; language-model training does the same under the names log-probabilities, temperature $$1$$, truncated ratios, advantage normalization and the critic.

</div>

**Its limits.** Better estimators reduce variance but cannot create information the logged data does not contain: actions the behavior policy never took, or took very rarely, stay unknown.

## References

Dudík, Miroslav, John Langford, and Lihong Li. 2011. "Doubly Robust Policy Evaluation and Learning." In *Proceedings of the 28th International Conference on Machine Learning (ICML)*.
{: #ref-dudik2011 .csl-entry}

Swaminathan, Adith, and Thorsten Joachims. 2015. "The Self-Normalized Estimator for Counterfactual Learning." In *Advances in Neural Information Processing Systems (NeurIPS)*.
{: #ref-swaminathan2015 .csl-entry}
