---
layout: "section"
lang: "en"
title: "Rejection sampling is a policy gradient"
slug: "rs-policy-gradient"
permalink: "/rs-policy-gradient"
---

With [the policy gradient](policy-gradient) and [baselines](pg-baselines) in hand, we can say precisely what the loop of [rejection sampling](rejection-sampling) computes, and what it leaves on the table.

## The same computation, written two ways

Run rejection sampling on the discount prompt, $$\pit=(0.5,0.3,0.2)$$, with a pass/fail checker that accepts only A.

-   **Sample and check.** Each sample is A with probability $$0.5$$, and B or C otherwise.
-   **Keep.** Only the A samples are kept; B and C are discarded.
-   **Fine-tune.** SFT on a kept A sample moves the logits along $$\grad\log\pit(A)=e_A-\pit=(0.5,-0.3,-0.2)$$; a discarded sample moves nothing.

That is exactly REINFORCE without a baseline: weight $$R=1$$ on A, weight $$R=0$$ on B and C. Per sample drawn, the average step is $$0.5\cdot(0.5,-0.3,-0.2)=(0.25,-0.15,-0.10)=\grad J$$.

|                | REINFORCE                 | rejection sampling                  |
|:---------------|:--------------------------|:------------------------------------|
| data           | own samples               | own samples                         |
| passing sample | weight $$R=1$$            | kept, weight $$1$$                  |
| failing sample | weight $$R=0$$            | discarded                           |
| update         | $$\sum R\,\grad\log\pit$$ | $$\sum_{\text{kept}}\grad\log\pit$$ |

In general, with $$R\in\{0,1\}$$ the expected reward on a prompt is its *pass rate*, $$p(s_0)=\Pr_{\bm a\sim\pit}[R=1\given s_0]$$.

<div class="theorem theorem-proposition" id="prop:filtered-sft" markdown="1">

**Proposition (Filtered SFT is a policy gradient)**

The expected gradient of SFT on the model's own passing samples is the REINFORCE gradient of the pass rate, with no baseline:

$$
\E_{\bm a\sim\pit(\cdot\given s_0)}\big[\1[R=1]\,\grad\log\pit(\bm a\given s_0)\big]=\grad p(s_0),
$$

where the *indicator* $$\1[R=1]$$ is $$1$$ if the sample passes and $$0$$ otherwise.

</div>
<div class="derivation" markdown="1">

**Step by step: why filtering is a policy gradient**

1. **SFT on kept samples** sums $$\grad\log\pit(\bm a\given s_0)$$ over samples with $$R=1$$.
2. **That equals summing $$R\,\grad\log\pit$$ over all samples**, since $$R=0$$ for the rest.
3. **Its expectation** is $$\grad\E[R]=\grad p(s_0)$$ by the [log-derivative trick](policy-gradient#lem:score).

</div>

Two consequences follow. First, rejection sampling climbs the right objective: it raises the pass rate. Second, it is the version *without* a baseline: the discarded B and C samples are never pushed down, whereas REINFORCE with $$b=0.5$$ would push B down directly.

## Many prompts: two ways to average

A training set has many prompts with different pass rates, and the kept samples from all of them are combined into one fine-tuning step. There are two natural ways, and each climbs a different total objective.

-   **Pool all kept samples** into one SFT set. Each kept sample counts once, so a prompt contributes in proportion to how many of its samples passed. This follows $$\grad p(s_0)$$ for each prompt and climbs the total pass rate $$\sum_{s_0}p(s_0)$$.
-   **Average within each prompt**, so each prompt counts once. Dividing a prompt's sum by its number of kept samples, about $$Np(s_0)$$, turns $$\grad p$$ into $$\grad p/p=\grad\log p$$. This climbs $$\sum_{s_0}\log p(s_0)$$, which values a *relative* improvement equally on every prompt.

<div class="example" markdown="1">

**Example: the same samples, averaged two ways**

Two prompts, $$N=8$$ samples each. On the easy prompt ($$p=0.75$$) six pass; on the hard prompt ($$p=0.25$$) two pass.

|                                         | easy prompt | hard prompt |
|:----------------------------------------|:-----------:|:-----------:|
| kept samples                            | 6 | 2 |
| share of the update, pooled             | $$6/8=75\%$$ | $$2/8=25\%$$ |
| share of the update, per-prompt average | $$50\%$$ | $$50\%$$ |

Raising the hard prompt from $$0.25$$ to $$0.26$$ is worth $$0.01$$ under the pooled objective and $$\ln(0.26/0.25)\approx0.039$$ under the per-prompt one; the same $$+0.01$$ on the easy prompt is worth $$0.01$$ and $$\ln(0.76/0.75)\approx0.013$$. Neither is wrong; they encode different priorities.

</div>

## What rejection sampling still lacks

Seen as REINFORCE, its gaps relative to full RL are easy to name.

-   **It ignores failures.** Failed samples are thrown away, which is REINFORCE with no baseline: nothing pushes probability *away* from wrong answers.
-   **It stalls on hard prompts.** If all $$N$$ samples fail, the prompt contributes nothing. A prompt with $$p=0.02$$ and $$N=8$$ produces no passing sample $$85\%$$ of the time ($$0.98^8$$).
-   **Pass or fail is all it sees.** It cannot tell an answer that barely passed from an excellent one, or a near miss from nonsense.
-   **It trains on stale samples.** A large batch is sampled, then trained on for a while, so later updates use data from an older model. Online RL samples small batches from the current model and updates after each one.
-   **It is only as good as the checker.** If the checker has loopholes, the loop keeps the responses that exploit them; optimizing a flawed score is called *reward hacking*. Nothing holds the model near where it started.

<div class="keyidea" markdown="1">

**Key idea**

The policy gradient is $$\E\big[(R-b)\,\grad\log\pit(\bm a\given s_0)\big]$$: SFT on the model's own samples, each weighted by how much better it did than a baseline. Rejection sampling is the special case with weights in $$\{0,1\}$$ and no baseline: stable and simple, but it learns less from each sample.

</div>

**The vanilla method.** Replace "keep the passing samples" by "weight every sample by $$R-b$$", with $$b$$ the prompt's mean reward, and train on all of them.

**Its limits.** The policy gradient still explores only by sampling: an answer the model never draws is never pushed up. The next page asks how much that costs.
