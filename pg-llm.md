---
layout: "section"
lang: "en"
title: "Tokens as actions"
slug: "pg-llm"
permalink: "/pg-llm"
---

The previous pages derived the policy gradient for any trajectory. Back to language models: what the estimator becomes for a response with one reward at the end, and how PPO, RLOO and GRPO differ in their choice of baseline.

## The estimator for a response

Writing a response is an [MDP](mdp): the prompt is the start state $$s_0$$, the state $$s_t$$ is the prompt plus the tokens so far, each token $$a_t$$ is an action, and the transition appends it. Take $$\gamma=1$$ and a single reward $$R(s_0,\bm a)$$ for the whole response $$\bm a$$, given at the end. Then every token's [reward-to-go](reward-to-go) is $$\hat R_t=R(s_0,\bm a)$$, and the [baseline form](state-baselines#eq:pg-baseline) becomes

$$
\grad J=\E_{s_0}\,\E_{\bm a\sim\pit(\cdot\given s_0)}\Big[\sum_{t}\big(R(s_0,\bm a)-b(s_t)\big)\,\grad\log\pit(a_t\given s_t)\Big]. \label{eq:llm-pg}
$$

If the baseline depends only on the prompt, $$b(s_t)=b(s_0)$$, it factors out of the sum. The sum of token log-probabilities is the [log-probability of the response](next-token#eq:seq-prob), so

$$
\grad J=\E_{s_0}\,\E_{\bm a}\big[(R-b(s_0))\,\grad\log\pit(\bm a\given s_0)\big],
$$

the [contextual-bandit gradient](many-prompts#eq:contextual-pg) of Part I with the whole response as one action. The MDP view and the bandit view coincide. They differ only in whether the baseline may change along the response.

<div class="keyidea" markdown="1">

**Key idea**

With one reward at the end and $$\gamma=1$$, REINFORCE on a language model is: sample a response, score it, and step along $$(R-b)\,\grad\log\pit(\bm a\given s_0)$$, where $$\log\pit(\bm a\given s_0)$$ is the sum of token log-probabilities. PPO, GRPO and RLOO are three answers to one question: *what is $$b$$?*

</div>

In RLHF the reward also carries a [per-token KL penalty](basic-loop#kl-in-reward), so $$\hat R_t$$ varies with $$t$$. Here we focus on the baseline.

## Three baselines

For each prompt $$s_0$$, sample a *group* of $$G$$ responses $$\bm a_1,\dots,\bm a_G$$ with rewards $$R_1,\dots,R_G$$. Write $$\bar R=\frac1G\sum_jR_j$$ for their mean and $$\hat\sigma$$ for their standard deviation.

-   **PPO: a learned value head.** $$b=V_\psi(s_t)$$, a critic that predicts the expected reward from each prefix. It changes along the response, so it can credit the [token where a solution went wrong](values#eq:token-adv). The cost: a second LLM-sized network, and a critic that must learn from one number per response.
-   **RLOO: leave one out.** $$b_i=\frac{1}{G-1}\sum_{j\ne i}R_j$$, the mean of the other rewards. One advantage per response, the same for all its tokens.
-   **GRPO: mean and scale.** $$\hat A_i=(R_i-\bar R)/\hat\sigma$$. Also one advantage per response.

[What RLOO and GRPO estimate](grpo#prop:group): RLOO is unbiased; the mean-only advantage $$R_i-\bar R$$ is RLOO scaled by $$(G-1)/G$$; and GRPO's division by $$\hat\sigma$$ changes the objective, to $$\sum_{s_0}2\arcsin\sqrt{p(s_0)}$$ instead of the total pass rate $$\sum_{s_0}p(s_0)$$, where $$p(s_0)$$ is the pass rate on prompt $$s_0$$. A prompt at $$p=0.02$$ gets $$3.6$$ times the weight of a prompt at $$p=0.5$$.

<div class="example" markdown="1">

**Example: where the factor $$3.6$$ comes from**

The GRPO update on a prompt is the unscaled gradient divided by $$\sqrt{p(1-p)}$$.

-   At $$p=0.5$$: $$\sqrt{0.5\cdot0.5}=0.5$$, so the weight is $$2$$.
-   At $$p=0.02$$: $$\sqrt{0.02\cdot0.98}=0.14$$, so the weight is $$7.14$$.

The ratio is $$7.14/2=3.6$$. The unscaled gradient on a hard prompt is small (it is proportional to $$p$$), and GRPO amplifies it about $$7\times$$.

</div>

## Experiment: a toy language model

To see these effects without a GPU, take the smallest model that keeps the structure.

-   **Prompts and responses.** $$8$$ prompts; responses of $$T=6$$ tokens from a vocabulary of $$3$$.
-   **Policy.** A table $$\pit(a_t\given s_0,t,a_{t-1})$$: one softmax per prompt, position and previous token.
-   **Reward.** Each prompt has a hidden target string and a threshold; the reward is $$1$$ if at least that many tokens match. The thresholds set the difficulty, with initial pass rates $$0.65$$, $$0.32$$, $$0.10$$ and $$0.02$$ (two prompts each).
-   **Update.** Sample $$G=8$$ responses per prompt and apply [](#eq:llm-pg) with one of five advantages: none, a running-mean baseline, a learned per-token value table (PPO-style, trained on the observed rewards), RLOO, and GRPO.

<figure id="fig:llm-var" markdown="1">

![Figure]({{ '/assets/figures/llm-toy-variance.png' | relative_url }})

<figcaption markdown="span">Relative variance $$\mathrm{tr}\,\mathrm{Cov}[\hat g]/\|\E\hat g\|^2$$ of each estimator at two fixed policies of the toy model (3,000 batches each). Lower is better; the ratio is comparable across estimators that differ by a scale factor.</figcaption>
</figure>

**Variance at a fixed policy.** [The figure above](#fig:llm-var) freezes the policy at pass rates $$0.29$$ and $$0.65$$ and measures each estimator's noise relative to its signal: the total variance of the batch gradient divided by the squared length of its mean. At $$0.65$$:

-   no baseline: $$26.9$$;
-   a global running mean (EMA in the figure): $$12.4$$;
-   RLOO, GRPO and the value table, which all adapt to each prompt: $$5.6$$ to $$7.3$$.

The value table is best because it is the only baseline that changes along the response. The unbiased estimators' mean gradients have cosine similarity above $$0.996$$ with the true gradient; GRPO's is $$2.1$$ times longer, from the $$1/\hat\sigma$$ factor.

<figure id="fig:llm-curves" markdown="1">

![Figure]({{ '/assets/figures/llm-toy-curves.png' | relative_url }})

<figcaption markdown="span">Training the toy model with each advantage, same learning rate, 10 seeds (10-update moving average, $$\pm2$$ standard errors). Left: all prompts. Right: the two hardest prompts.</figcaption>
</figure>

**Training.** At one fixed learning rate the four unbiased estimators produce indistinguishable curves, ending at a pass rate of $$0.69$$. With $$64$$ samples per batch, noise is not the bottleneck in this toy, and all four follow the same expected gradient. GRPO reaches $$0.94$$. The right panel shows why: on the two hardest prompts it reaches $$0.84$$ while the others stay near $$0.12$$. That is the $$7\times$$ amplification of the example above at work.

<div class="pitfall" markdown="1">

**Pitfall: reading this experiment**

It does *not* show that GRPO is better than RLOO. A larger learning rate, or reweighting prompts on purpose, would close much of the gap, and on real models the same amplification also magnifies noise on nearly solved prompts. It shows that a choice presented as "just a baseline" changes the objective, and that reducing variance and reweighting prompts are different levers.

</div>

## From the math to the code

| Math              | CartPole                            | LLM post-training                                         |
|:------------------|:------------------------------------|:----------------------------------------------------------|
| $$s_t$$           | 4-d physics state                   | prompt + tokens so far                                    |
| $$a_t\sim\pit$$   | `Categorical(logits).sample()`      | next-token sampling (vLLM, SGLang)                        |
| $$\grad\log\pit$$ | autograd through `log_prob`         | sum of token log-prob gradients                           |
| $$\hat R_t$$      | rewards-to-go, computed backwards   | $$R(s_0,\bm a)$$, plus KL shaping in RLHF                 |
| $$b$$             | $$V_\psi(s)$$ network               | value head (PPO), group mean (GRPO), leave-one-out (RLOO) |
| update            | one Adam step per episode           | clipped surrogate, several minibatch passes (PPO)         |

**The vanilla method.** Sample a group of responses per prompt, compute one advantage per response from the group, and step on $$-\sum_i\hat A_i\log\pit(\bm a_i\given s_0)$$.

**Its limits.** One advantage per response cannot tell which token mattered; a value head can, but it is expensive and hard to train from one reward per response. And each batch is still used once. The next chapter learns values to estimate per-token advantages, and the one after reuses each batch safely.
