---
layout: "section"
lang: "en"
title: "The basic RL loop"
slug: "basic-loop"
permalink: "/basic-loop"
---

We know [where the KL-regularized objective ends up](kl-optimum) and [how to estimate its KL from samples](kl-estimators). This page combines them into the simplest algorithm that optimizes the objective. It is REINFORCE with a baseline ([Baselines](pg-baselines)), applied to a reward that includes the KL penalty. GRPO, PPO and the other optimizers on this site are refinements of this loop, and each refinement changes one or two of its steps.

## The loop

**Inputs.** The SFT model $$\pi_{\text{SFT}}$$, a reward function $$R$$ (here the answer key), a set of prompts, the KL coefficient $$\beta$$, a step size $$\eta$$ and a batch size $$B$$.

**Initialization.** Set the policy $$\pit\gets\pi_{\text{SFT}}$$, and keep a frozen copy $$\pi_{\text{ref}}\gets\pi_{\text{SFT}}$$.

**Repeat:**

1.  **Sample prompts.** Draw a batch of $$B$$ prompts. Write $$s_{i,0}$$ for the $$i$$-th prompt and $$s_{i,t}$$ for that prompt followed by the first $$t$$ tokens of its response.

2.  **Generate.** For each prompt, sample one response $$\bm a_i\sim\pit(\cdot\given s_{i,0})$$ at temperature $$1$$, so the samples come from the policy whose log-probabilities appear in the update ([Sampling responses for training](training-samples)).

3.  **Score.** Compute the *KL-shaped reward* of each response:

    $$
    \tilde R_i=R(s_{i,0},\bm a_i)-\beta\sum_{t}k_1(i,t),\qquad k_1(i,t)=\log\frac{\pit(a_{i,t}\given s_{i,t})}{\pi_{\text{ref}}(a_{i,t}\given s_{i,t})}. \label{eq:shaped-reward}
    $$

    This needs the checker's verdict and one forward pass of the reference on the sampled tokens. $$\tilde R_i$$ is treated as a fixed number: no gradient flows through it.

4.  **Baseline.** Compute the batch mean $$b=\frac1B\sum_i\tilde R_i$$ and the weights $$\hat A_i=\tilde R_i-b$$. The weight of a sample, how much better it did than the baseline, is called its *advantage*.

5.  **Update.** Take one gradient step on the policy:

    $$
    \theta\gets\theta+\eta\,\frac1B\sum_{i=1}^B\hat A_i\,\grad\log\pit(\bm a_i\given s_{i,0}), \label{eq:vanilla-update}
    $$

    where $$\log\pit(\bm a_i\given s_{i,0})=\sum_t\log\pit(a_{i,t}\given s_{i,t})$$. In code: `loss = -(adv * logp_seq).mean()`, then one optimizer step.

6.  **Discard the samples.** The policy has changed, so this batch no longer comes from $$\pit$$: it is *off-policy*. Go back to step 1.

<div class="example" markdown="1">

**Example: one step on the running example**

Take a batch of $$B=4$$, all copies of the discount prompt, with $$\pit=\pi_{\text{ref}}=(0.5,0.3,0.2)$$ and the answer key $$R=(1,0,0)$$.

1.  The four samples are A, B, A, C.
2.  The policy still equals the reference, so every $$k_1=0$$ and $$\tilde R=(1,0,1,0)$$.
3.  $$b=0.5$$, so the advantages are $$\hat A=(0.5,-0.5,0.5,-0.5)$$.
4.  With logits over the three answers, $$\grad\log\pit(a)=e_a-\pit$$ ([the softmax score](policy-gradient#eq:softmax-score)). The average of $$\hat A_i(e_{a_i}-\pit)$$ over the four samples is $$(0.25,-0.125,-0.125)$$. With $$\eta=1$$, the new policy is $$\mathrm{softmax}(\log\pi_{\text{ref}}+(0.25,-0.125,-0.125))=(0.593,\ 0.244,\ 0.163)$$.

Accuracy rises from $$0.50$$ to $$0.59$$ in one step. From now on $$\pit\ne\pi_{\text{ref}}$$, so in the next batch the $$k_1$$ terms are no longer zero, and they start pulling the policy back.

</div>

## Why the KL goes in the reward {#kl-in-reward}

Step 3 puts the KL penalty into the reward, using $$k_1$$. Why is that right? What the update needs from the penalty is its *gradient*, $$\grad\KL(\pit\,\Vert\,\pi_{\text{ref}})$$. Write $$\psi(a)=\grad\log\pit(a)$$ for the score of one sampled answer; it [averages to zero](pg-baselines#lem:zero-mean).

<div class="derivation" markdown="1">

**Step by step: the gradient of the KL**

1. **Write the KL as an average of $$k_1$$.** $$\KL=\sum_a\pit(a)\,k_1(a)$$, and both factors depend on $$\theta$$.
2. **Product rule.** Using $$\grad\pit=\pit\psi$$: $$\grad\KL=\sum_a\pit(a)\psi(a)\,k_1(a)+\sum_a\pit(a)\,\grad k_1(a)=\E[\psi\,k_1]+\E[\grad k_1]$$.
3. **The second term vanishes.** $$\grad k_1=\grad\log\pit-\grad\log\pi_{\text{ref}}=\psi$$, since the reference is frozen, and $$\E[\psi]=0$$.
4. **Result.** $$\grad\KL=\E[\psi\,k_1]$$.

</div>

The right-hand side is exactly what step 5 computes for the penalty part of the reward: the score times $$k_1$$, with $$k_1$$ held fixed. So treating $$-\beta k_1$$ as part of the reward gives the correct gradient of the penalty. Two consequences:

-   **$$k_1$$ must be a reward, not a loss.** Differentiated as a loss, its expected gradient is $$\E[\grad k_1]=\E[\psi]=0$$: no signal at all.
-   **Per-token values add up to the response's log-ratio.** $$\sum_tk_1(t)=\log\frac{\pit(\bm a\given s_0)}{\pi_{\text{ref}}(\bm a\given s_0)}$$, so [](#eq:shaped-reward) is the response-level penalty split across tokens.

The lower-variance estimator $$k_3$$ behaves differently: used as a reward it gives a biased gradient. GRPO instead adds $$\beta k_3$$ directly to the loss, which gives a different but well-behaved penalty.

{% include practice.html notebook="kl_penalty" exercise="5" functions="kl_grad_via_reward" %}

## A working implementation

The loop is short enough to run on the running example, where the "model" is a softmax over the three answers. The code follows the six steps.

{% include practice.html notebook="kl_penalty" exercise="4" functions="basic_loop_update" %}

<details markdown="1">
<summary>Show code</summary>

```python
rng = np.random.default_rng(0)
pi_ref = np.array([0.5, 0.3, 0.2])   # frozen SFT model
R = np.array([1.0, 0.0, 0.0])        # answer key: A correct
beta, eta, B = 1/3, 0.1, 64
theta = np.log(pi_ref)               # policy starts at SFT
for step in range(3000):
    pi = np.exp(theta) / np.exp(theta).sum()
    a = rng.choice(3, size=B, p=pi)  # 2. generate
    k1 = np.log(pi[a] / pi_ref[a])   # 3. KL estimate
    Rs = R[a] - beta * k1            #    shaped reward
    adv = Rs - Rs.mean()             # 4. baseline
    score = np.eye(3)[a] - pi        #    grad log pi(a)
    theta += eta * (adv[:, None] * score).mean(0)  # 5. update
```

*Output* (printing $$\pit$$ at a few steps):

```
step    0  pi = [0.5   0.3   0.2  ]  accuracy = 0.500
step   10  pi = [0.587 0.243 0.17 ]  accuracy = 0.587
step  100  pi = [0.855 0.081 0.064]  accuracy = 0.855
step 1000  pi = [0.949 0.029 0.022]  accuracy = 0.949
step 2999  pi = [0.953 0.028 0.019]  accuracy = 0.953
closed form pi* = [0.953 0.028 0.019]
```

</details>

The loop converges to the [closed-form optimum](kl-optimum#the-running-example) for $$\beta=1/3$$. This is the numerical check that the pieces fit: the KL-shaped reward with $$k_1$$, the baseline and the policy gradient together optimize exactly [the objective](kl-objective#eq:kl-rl).

For a real language model the structure is the same. Step 2 calls the model's sampling routine; step 3 runs the checker on each full response and the reference model on the sampled tokens; step 5 sums token log-probabilities into $$\log\pit(\bm a_i\given s_{i,0})$$ and minimizes `-(adv * logp_seq).mean()`.

<div class="keyidea" markdown="1">

**Key idea**

The basic RL loop is REINFORCE with a batch-mean baseline on the KL-shaped reward $$R-\beta\sum_tk_1$$. Every refinement that follows changes one of its six steps.

</div>

**The vanilla method.** The six steps above.

**Its limits.** One baseline for the whole batch mixes easy and hard prompts; each batch is used for one step only, although generation is the expensive part; nothing limits the size of a step; and every token of a response gets the same credit. [The next chapter](reasoning-with-grpo) takes on the first two with GRPO: a baseline from a group of samples of the same prompt, and a batch reused for a few steps.
