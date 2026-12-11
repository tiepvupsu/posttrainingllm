---
layout: "section"
lang: "en"
title: "Summary"
slug: "ac-summary"
permalink: "/ac-summary"
---

-   [A critic is a regression model](critic-targets); the only design choice is its target. The Monte Carlo return is unbiased and noisy; the TD target $$r_t+\gamma V_\psi(s_{t+1})$$ is smooth and as wrong as the critic; $$n$$-step targets lie in between. Targets are constants, and only a real termination sets $$V=0$$.

-   [Actor–critic (A2C)](a2c) replaces $$\hat R_t-V_\psi(s_t)$$ by the TD error $$\delta_t$$ and updates every $$K$$ steps instead of once per episode.

-   [GAE](gae) averages all $$n$$-step advantages with weights $$\lambda^{n-1}$$, which collapses to $$\hat A_t=\sum_k(\gamma\lambda)^k\delta_{t+k}$$, computed backwards in one pass. $$\lambda=0$$ is A2C, $$\lambda=1$$ is REINFORCE with a baseline. $$\gamma$$ defines the problem; $$\lambda$$ sets how much the estimator trusts the critic.

-   [In practice](gae-experiment): on a 0.5B language model with a $$0/1$$ reward at the end, the critic's explained variance stayed near $$0$$, and $$\lambda=1$$ beat $$\lambda=0.95$$ ($$0.99$$ against $$0.96$$ test accuracy). On CartPole, $$\lambda=0$$ never learns in $$150$$k steps, $$\lambda=1$$ learns noisily, and $$\lambda=0.95$$ is fastest and most stable. Treating the time limit as failure costs stability.

-   [In PPO-RLHF](ac-llm) the KL goes into a per-token reward, $$\gamma=1$$, and GAE runs over tokens. With $$\lambda=0.95$$ the final reward barely reaches tokens a hundred positions from the end. A critic on language is hard to train; GRPO is GAE with $$\lambda=1$$ and the critic replaced by the group mean.

## Further reading

-   [Sutton and Barto 2018](#ref-sutton2018), Chapters 7 and 12: $$n$$-step methods and eligibility traces, the origin of $$\lambda$$.
-   [Mnih and others 2016](#ref-mnih2016a3c): A3C, asynchronous actor–critic.
-   [Schulman and others 2016](#ref-schulman2016gae): generalized advantage estimation.
-   [Pardo and others 2018](#ref-pardo2018): time limits in reinforcement learning.
-   [Ouyang and others 2022](#ref-ouyang2022): InstructGPT, PPO-RLHF with a critic initialized from the reward model.
-   [Yuan and others 2025](#ref-yuan2025vcppo): why PPO's critic fails on long chains of thought, and value pre-training.

## References

Mnih, Volodymyr, Adria Puigdomenech Badia, Mehdi Mirza, Alex Graves, Timothy Lillicrap, Tim Harley, David Silver, and Koray Kavukcuoglu. 2016. "Asynchronous Methods for Deep Reinforcement Learning." In *International Conference on Machine Learning*.
{: #ref-mnih2016a3c .csl-entry}

Ouyang, Long, and others. 2022. "Training Language Models to Follow Instructions with Human Feedback." In *Advances in Neural Information Processing Systems*.
{: #ref-ouyang2022 .csl-entry}

Pardo, Fabio, Arash Tavakoli, Vitaly Levdik, and Petar Kormushev. 2018. "Time Limits in Reinforcement Learning." In *International Conference on Machine Learning*.
{: #ref-pardo2018 .csl-entry}

Schulman, John, Philipp Moritz, Sergey Levine, Michael Jordan, and Pieter Abbeel. 2016. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." In *International Conference on Learning Representations*.
{: #ref-schulman2016gae .csl-entry}

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}

Yuan, Yufeng, Yu Yue, Ruofei Zhu, Tiantian Fan, and Lin Yan. 2025. "What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret." *arXiv Preprint arXiv:2503.01491*.
{: #ref-yuan2025vcppo .csl-entry}
