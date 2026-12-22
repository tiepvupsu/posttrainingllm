---
layout: "section"
lang: "en"
title: "Summary"
slug: "pg-many-steps-summary"
permalink: "/pg-many-steps-summary"
---

-   [The policy gradient](pg-derive) follows from the factorized probability of a trajectory, the log-derivative trick, and the fact that the environment terms have zero gradient. The result, $$\E[\sum_t\grad\log\pit(a_t\given s_t)R(\tau)]$$, needs samples but no model of the world.

-   [In code](pg-implement) it is a surrogate loss $$-\sum_tw_t\log\pit(a_t\given s_t)$$ with constant weights. Its gradient is the estimate; its value means nothing.

-   [The score has mean zero at every state](pg-eglp), so anything fixed before an action can be removed from its weight. This drops past rewards ([reward-to-go](reward-to-go)) and allows a [state baseline](state-baselines), best near $$V^\pi(s_t)$$.

-   [All valid weights](advantage-forms) share the same expected gradient as the advantage $$A^\pi(s_t,a_t)$$; algorithms differ in how they estimate it.

-   [REINFORCE](reinforce) on a 0.5B model: adding $$1$$ to every reward held test accuracy near $$0.73$$ for $$30$$ steps while the $$0/1$$ runs passed $$0.95$$. On CartPole the same mistake shows as instability after success. With $$0/1$$ rewards, no baseline is rejection sampling one step at a time, and works.

-   [For a response with one reward at the end](pg-llm), the MDP collapses to a contextual bandit over responses. RLOO is unbiased, mean-only GRPO is RLOO times $$(G-1)/G$$, and GRPO's $$1/\hat\sigma$$ climbs $$\sum_{s_0}2\arcsin\sqrt{p(s_0)}$$ instead of $$\sum_{s_0}p(s_0)$$.

## Further reading

-   [Achiam 2018](#ref-achiam2018spinningup): Spinning Up, Parts 1–3, the companion to this chapter and the previous one.
-   [Sutton and Barto 2018](#ref-sutton2018), Chapter 13: policy gradients.
-   [Williams 1992](#ref-williams1992): REINFORCE and the likelihood-ratio estimator.
-   [Sutton and others 2000](#ref-sutton2000): the policy gradient theorem with function approximation.
-   [Greensmith, Bartlett, and Baxter 2004](#ref-greensmith2004): variance reduction with baselines, including the optimal baseline.
-   [Ahmadian and others 2024](#ref-ahmadian2024): "Back to Basics", the case for REINFORCE and RLOO in RLHF.
-   [Shao and others 2024](#ref-shao2024): DeepSeekMath, which introduced GRPO.
-   [Liu and others 2025](#ref-liu2025drgrpo): Dr. GRPO, on the biases from length and standard-deviation normalization.

## References

Achiam, Joshua. 2018. "Spinning up in Deep Reinforcement Learning." <https://spinningup.openai.com>.
{: #ref-achiam2018spinningup .csl-entry}

Ahmadian, Arash, and others. 2024. "Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs." In *Annual Meeting of the Association for Computational Linguistics*.
{: #ref-ahmadian2024 .csl-entry}

Greensmith, Evan, Peter L. Bartlett, and Jonathan Baxter. 2004. "Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning." *Journal of Machine Learning Research* 5: 1471–1530.
{: #ref-greensmith2004 .csl-entry}

Liu, Zichen, and others. 2025. "Understanding R1-Zero-Like Training: A Critical Perspective." *arXiv Preprint arXiv:2503.20783*.
{: #ref-liu2025drgrpo .csl-entry}

Shao, Zhihong, and others. 2024. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." *arXiv Preprint arXiv:2402.03300*.
{: #ref-shao2024 .csl-entry}

Sutton, Richard S., David McAllester, Satinder Singh, and Yishay Mansour. 2000. "Policy Gradient Methods for Reinforcement Learning with Function Approximation." In *Advances in Neural Information Processing Systems*.
{: #ref-sutton2000 .csl-entry}

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.
{: #ref-sutton2018 .csl-entry}

Williams, Ronald J. 1992. "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning." *Machine Learning* 8: 229–56.
{: #ref-williams1992 .csl-entry}
