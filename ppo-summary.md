---
layout: "section"
lang: "en"
title: "Summary"
slug: "ppo-summary"
permalink: "/ppo-summary"
---

-   [In RL the policy collects its own data](step-size), so an oversized step can remove the evidence needed to undo it. One noisy sample and a large step collapse the running example onto the wrong answer.

-   [The performance difference lemma](step-size#lem:pdl) gives $$J(\pi')-J(\pi)$$ exactly as the old advantage summed over the new policy's trajectory. Swapping in the old policy's states gives the surrogate $$\E[\rho_tA_t]$$, which matches the policy gradient at $$\pi'=\pi$$ and is trustworthy only within a small KL: the trust region. For a response with one reward at the end the surrogate is exact, and the obstacle is the variance of the sequence ratio.

-   [Measuring steps by KL](trpo) ($$\approx\frac12d^\top Fd$$) gives the natural gradient $$F^{-1}g$$. On a softmax it is the reward minus its mean, independent of the policy, so it does not stall near deterministic policies. TRPO computes it with conjugate gradient and a line search, which does not scale to language models.

-   [PPO's clip](ppo-clip) removes a sample's gradient once its ratio leaves $$[1-\epsilon,1+\epsilon]$$ in the helpful direction, and keeps it in the harmful one. It limits each sample's incentive, not the policy change: shared parameters move clipped actions and unsampled ones. [Monitor](ppo-details) the KL, clip fraction, explained variance and entropy.

-   [On a 0.5B language model](ppo-experiment), four epochs without the clip drove the KL above $$4$$ and the accuracy to $$0$$ within ten steps, with no way back because all-wrong groups have zero GRPO advantage. Four clipped epochs were safe but ended below one epoch ($$0.87$$ against $$0.95$$). On CartPole, ten clipped epochs were fast and stable on every seed.

-   [PPO-RLHF](ppo-llm) is GAE over tokens plus the per-token clipped update. GRPO keeps the clipped update and replaces the critic with a group baseline and the in-reward KL with a $$k_3$$ loss term.

## Further reading

-   [Kakade and Langford 2002](#ref-kakade2002): conservative policy iteration and the performance difference lemma.
-   [Kakade 2001](#ref-kakade2001npg): the natural policy gradient.
-   [Schulman and others 2015](#ref-schulman2015trpo): TRPO.
-   [Schulman and others 2017](#ref-schulman2017): PPO.
-   [Engstrom and others 2020](#ref-engstrom2020) and [Andrychowicz and others 2021](#ref-andrychowicz2021): which implementation details of PPO matter.
-   [Huang and others 2022](#ref-huang2022ppo37): the 37 implementation details of PPO, with code.
-   [Ziegler and others 2019](#ref-ziegler2019) and [Ouyang and others 2022](#ref-ouyang2022): PPO for RLHF.
-   [Shao and others 2024](#ref-shao2024): GRPO.

## References

Andrychowicz, Marcin, Anton Raichuk, Piotr Stańczyk, Manu Orsini, Sertan Girgin, Raphaël Marinier, Léonard Hussenot, et al. 2021. "What Matters for on-Policy Deep Actor-Critic Methods? A Large-Scale Study." In *International Conference on Learning Representations*.
{: #ref-andrychowicz2021 .csl-entry}

Engstrom, Logan, Andrew Ilyas, Shibani Santurkar, Dimitris Tsipras, Firdaus Janoos, Larry Rudolph, and Aleksander Madry. 2020. "Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO." In *International Conference on Learning Representations*.
{: #ref-engstrom2020 .csl-entry}

Huang, Shengyi, Rousslan Fernand Julien Dossa, Antonin Raffin, Anssi Kanervisto, and Weixun Wang. 2022. "The 37 Implementation Details of Proximal Policy Optimization." In *ICLR Blog Track*.
{: #ref-huang2022ppo37 .csl-entry}

Kakade, Sham. 2001. "A Natural Policy Gradient." In *Advances in Neural Information Processing Systems*.
{: #ref-kakade2001npg .csl-entry}

Kakade, Sham, and John Langford. 2002. "Approximately Optimal Approximate Reinforcement Learning." In *International Conference on Machine Learning*.
{: #ref-kakade2002 .csl-entry}

Ouyang, Long, and others. 2022. "Training Language Models to Follow Instructions with Human Feedback." In *Advances in Neural Information Processing Systems*.
{: #ref-ouyang2022 .csl-entry}

Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. "Proximal Policy Optimization Algorithms." *arXiv Preprint arXiv:1707.06347*.
{: #ref-schulman2017 .csl-entry}

Schulman, John, Sergey Levine, Pieter Abbeel, Michael Jordan, and Philipp Moritz. 2015. "Trust Region Policy Optimization." In *International Conference on Machine Learning*.
{: #ref-schulman2015trpo .csl-entry}

Shao, Zhihong, and others. 2024. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." *arXiv Preprint arXiv:2402.03300*.
{: #ref-shao2024 .csl-entry}

Ziegler, Daniel M., and others. 2019. "Fine-Tuning Language Models from Human Preferences." *arXiv Preprint arXiv:1909.08593*.
{: #ref-ziegler2019 .csl-entry}
