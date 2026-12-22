---
layout: "section"
lang: "en"
title: "Best-of-N: spending compute when answering"
slug: "best-of-n"
permalink: "/best-of-n"
---

[Distillation](distillation) spends compute once, at training time, so that every later answer is cheap. *Best-of-$$N$$* makes the opposite trade: no training at all, but more compute on every query. Sample $$N$$ responses from the model and return the best one. It is the simplest way to turn extra computation into better answers, and comparing it with RL tells us something about what RL learns.

## Three ways to pick the best

-   **With a verifier.** Return any response that passes the check (unit tests, an answer key). This needs the checker at serving time.
-   **With a reward model.** Score all $$N$$ responses with a [reward model](reward-model) and return the highest-scoring one. This works for open-ended tasks.
-   **By majority vote.** For questions with a short final answer, return the answer that appears most often among the $$N$$ responses, a method called *self-consistency* ([Wang and others 2023](#ref-wang2023selfconsistency)). This needs neither a checker nor a reward model.

## How much it helps: pass@N

With a perfect verifier, best-of-$$N$$ succeeds if at least one of the $$N$$ samples is correct. If a prompt has pass rate $$p$$ and the samples are independent, each sample fails with probability $$1-p$$, all $$N$$ fail with probability $$(1-p)^N$$, and, as in [rejection sampling](rejection-sampling#in-practice),

$$
\text{pass@}N=1-(1-p)^N. \label{eq:pass-at-n}
$$

<div class="example" markdown="1">

**Example: pass@N for an easy and a hard prompt**

| | $$N=1$$ | $$N=2$$ | $$N=4$$ | $$N=8$$ | $$N=64$$ |
|:--|:--:|:--:|:--:|:--:|:--:|
| discount prompt, $$p=0.5$$ | $$0.50$$ | $$0.75$$ | $$0.94$$ | $$0.996$$ | $$1.00$$ |
| hard prompt, $$p=0.02$$ | $$0.02$$ | $$0.04$$ | $$0.08$$ | $$0.15$$ | $$0.73$$ |

On the discount prompt, best-of-$$4$$ from the SFT model ($$0.94$$) almost matches the RL model's single answer ($$0.95$$, [the closed-form optimum](kl-optimum#the-running-example) at $$\beta=1/3$$). On the hard prompt, even $$64$$ samples leave a quarter of the cases unsolved.

</div>

<div class="example" markdown="1">

**Example: majority vote on the discount prompt**

With no checker, take the most common of $$N$$ answers sampled from $$(0.5,0.3,0.2)$$, breaking ties at random. The majority answer is A with probability $$0.50$$ for $$N=1$$, $$0.56$$ for $$N=3$$, $$0.61$$ for $$N=5$$ and $$0.70$$ for $$N=9$$. It helps more slowly than a verifier, because one correct sample is not enough: the correct answer must also be the most common one. If the model's most likely answer were wrong, majority voting would make things worse.

</div>

{% include practice.html notebook="rejection_sampling" exercise="2" functions="pass_at_k" %}

## What the comparison says about RL

The left panel of [the toy experiment's figure](distillation#fig:landscape-bon) shows pass@$$N$$ for the SFT and RL policies. The SFT model's best-of-$$8$$ ($$0.998$$) is *higher* than the RL model's single-sample pass rate ($$0.91$$). The discount prompt says the same: the SFT model can already produce the right answer half the time; RL mostly makes it produce that answer *first*.

This is at the center of a live research question: RL with verifiable rewards largely *sharpens* the distribution, turning pass@$$k$$ into pass@1, and it is debated how much it teaches beyond what sampling could already find ([Yue and others 2025](#ref-yue2025)). It matches the limit we met in [exploration](exploration): RL can only reinforce answers the model sometimes samples.

## With a learned scorer: the winner's curse

When the scorer is a reward model rather than a verifier, best-of-$$N$$ has a subtler problem. The reward model's score is the true quality plus an error. Taking the *maximum* of $$N$$ noisy scores selects not only for quality but also for large errors: the same upward bias as [picking the best average](exploration#estimating-an-arms-mean).

<div class="example" markdown="1">

**Example: four equally good responses**

Suppose $$4$$ responses have the same true quality, and the reward model scores each with independent noise of standard deviation $$1$$. The highest of the $$4$$ scores is, on average, about $$1.03$$ above the true quality (the average maximum of $$4$$ standard normal values). The selected response is no better than the others, but its score says it is. With more samples the gap grows, roughly like $$\sqrt{2\ln N}$$.

</div>

*In code:*

```python
rng = np.random.default_rng(0)
for N in [1, 4, 16, 64]:
    noise = rng.standard_normal((200_000, N))  # reward-model error
    gap = noise.max(axis=1).mean()   # score of the pick
    print(f"N={N:3d}: chosen score is {gap:.2f} too high")
```

*Output:*

```
N=  1: chosen score is 0.00 too high
N=  4: chosen score is 1.03 too high
N= 16: chosen score is 1.76 too high
N= 64: chosen score is 2.34 too high
```

The same effect appears whenever we select or optimize against a noisy estimate. It is called the *winner's curse*, and it is the simplest form of [reward hacking](rlhf-hacking#reward-hacking). Best-of-$$N$$ is a mild form of optimization: the best-of-$$N$$ policy stays within a KL of at most $$\ln N-\frac{N-1}{N}$$ nats of the base model ([Beirami and others 2024](#ref-beirami2024bon)), about $$0.64$$ for $$N=4$$. RL can move much further, which is why it finds the reward model's errors faster.

<div class="keyidea" markdown="1">

**Key idea**

Best-of-$$N$$ turns inference compute into accuracy with no training: pass@$$N=1-(1-p)^N$$ with a verifier. With a learned scorer, the maximum of noisy scores is biased upward.

</div>

**The vanilla method.** Sample $$N$$ responses at temperature $$1$$; return one that passes the verifier, the highest-scoring one, or the majority answer.

**Its limits.** It costs about $$N$$ times the generation on every query, forever; it needs a judge at serving time (except majority vote, which works only for short answers); and it cannot help where the model never succeeds. In practice the two trades are combined: RL and distillation make the model good, and modest best-of-$$N$$ helps on the hardest queries. The next page puts all the pieces together.

## References

Beirami, Ahmad, and others. 2024. "Theoretical Guarantees on the Best-of-n Alignment Policy." *arXiv Preprint arXiv:2401.01879*.
{: #ref-beirami2024bon .csl-entry}

Wang, Xuezhi, and others. 2023. "Self-Consistency Improves Chain of Thought Reasoning in Language Models." In *International Conference on Learning Representations*.
{: #ref-wang2023selfconsistency .csl-entry}

Yue, Yang, and others. 2025. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" *arXiv Preprint arXiv:2504.13837*.
{: #ref-yue2025 .csl-entry}
