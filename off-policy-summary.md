---
layout: "section"
lang: "en"
title: "Summary"
slug: "off-policy-summary"
permalink: "/off-policy-summary"
---

-   [The behavior policy](is-revisited) $$\pi_b$$ produced the samples; the target policy $$\pi$$ is the one being trained. The importance ratio $$\pi/\pi_b$$ turns an average over $$\pi_b$$ into one over $$\pi$$, provided $$\pi_b$$ covers every action $$\pi$$ can take.

-   [A response's weight](is-revisited#the-weight-of-a-whole-response) is a product of per-token ratios, and its variance grows like $$m^T-1$$: a two-point mismatch per token gives variance $$4.3$$ at $$1{,}000$$ tokens. Language-model methods use one ratio per token and accept a small bias.

-   [Truncating a ratio](truncated-is) at $$c$$ bounds the variance at the cost of bias. It is cheap for per-token ratios and expensive for products. V-trace and Retrace put truncated ratios into value targets.

-   [The inference engine and the trainer](truncated-is#engine-mismatch) compute slightly different probabilities for the same weights. A per-token weight $$\min(\pi_{\theta_{\text{old}}}/\pi_b,\,c)$$ corrects it at almost no cost. Sample at temperature $$1$$ without top-$$p$$ during training.

-   [Asynchronous training](async-rl) overlaps generation and learning and is much faster; decoupled PPO uses the sampler for the importance weight and the current policy for the clip.

-   [Off-policy evaluation](ope-estimators) transfers: record probabilities, check support, cap weights, self-normalize, and subtract a model of the reward.

## Further reading

-   [Precup, Sutton, and Singh 2000](#ref-precup2000): per-decision importance sampling.
-   [Munos and others 2016](#ref-munos2016): Retrace.
-   [Espeholt and others 2018](#ref-espeholt2018): IMPALA and V-trace.
-   [Hilton, Cobbe, and Schulman 2022](#ref-hilton2022): decoupled PPO.
-   [Noukhovitch and others 2025](#ref-noukhovitch2025): asynchronous RLHF.
-   [Swaminathan and Joachims 2015](#ref-swaminathan2015) and [Dudík, Langford, and Li 2011](#ref-dudik2011): self-normalized and doubly robust estimators.

## References

Dudík, Miroslav, John Langford, and Lihong Li. 2011. "Doubly Robust Policy Evaluation and Learning." In *Proceedings of the 28th International Conference on Machine Learning (ICML)*.
{: #ref-dudik2011 .csl-entry}

Espeholt, Lasse, Hubert Soyer, Rémi Munos, Karen Simonyan, Volodymyr Mnih, Tom Ward, Yotam Doron, et al. 2018. "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures." In *Proceedings of the 35th International Conference on Machine Learning (ICML)*.
{: #ref-espeholt2018 .csl-entry}

Hilton, Jacob, Karl Cobbe, and John Schulman. 2022. "Batch Size-Invariance for Policy Optimization." In *Advances in Neural Information Processing Systems (NeurIPS)*.
{: #ref-hilton2022 .csl-entry}

Munos, Rémi, Tom Stepleton, Anna Harutyunyan, and Marc G. Bellemare. 2016. "Safe and Efficient Off-Policy Reinforcement Learning." In *Advances in Neural Information Processing Systems (NeurIPS)*.
{: #ref-munos2016 .csl-entry}

Noukhovitch, Michael, Shengyi Huang, Sophie Xhonneux, Arian Hosseini, Rishabh Agarwal, and Aaron Courville. 2025. "Asynchronous RLHF: Faster and More Efficient Off-Policy RL for Language Models." In *International Conference on Learning Representations (ICLR)*.
{: #ref-noukhovitch2025 .csl-entry}

Precup, Doina, Richard S. Sutton, and Satinder Singh. 2000. "Eligibility Traces for Off-Policy Policy Evaluation." In *Proceedings of the 17th International Conference on Machine Learning (ICML)*.
{: #ref-precup2000 .csl-entry}

Swaminathan, Adith, and Thorsten Joachims. 2015. "The Self-Normalized Estimator for Counterfactual Learning." In *Advances in Neural Information Processing Systems (NeurIPS)*.
{: #ref-swaminathan2015 .csl-entry}
