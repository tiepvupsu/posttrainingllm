---
layout: "section"
lang: "en"
title: "Notation"
slug: "notation"
permalink: "/notation"
---

The symbols used on this site, with where each is defined. The same letters mean the same things on every page.

## Text and the model

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\mathcal V$$ | the vocabulary: the fixed set of tokens; $$\vert\mathcal V\vert$$ is its size | [Tokens](tokens#tokens-and-the-vocabulary) |
| $$s_0$$ | the prompt, as a sequence of tokens | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$a_t$$ | the token the model writes at step $$t$$ (an *action*) | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$s_t$$ | the *state* at step $$t$$: the prompt and the tokens written so far, $$s_t=(s_0,a_0,\dots,a_{t-1})$$ | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\bm a$$ | a whole response, $$\bm a=(a_0,\dots,a_{T-1})$$, ending with the end-of-turn token | [The next-token model](next-token#the-probability-of-a-whole-response) |
| $$T$$ | the length of a response, in tokens | [The next-token model](next-token#the-probability-of-a-whole-response) |
| $$\theta$$ | the model's weights | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$z$$ | the *logits*: one number per vocabulary token, output by the model for the next position | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\pit(a_t\given s_t)$$ | the probability that the model with weights $$\theta$$ writes $$a_t$$ after $$s_t$$; the softmax of $$z$$ | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\pit(\cdot\given s_t)$$ | the whole next-token distribution at $$s_t$$ (the *policy* at that state) | [The next-token model](next-token#logits-softmax-and-the-policy) |
| $$\pit(\bm a\given s_0)$$ | the probability of a whole response: the product of its token probabilities | [The next-token model](next-token#eq:seq-prob) |
| $$e_a$$ | the one-hot vector of token $$a$$: $$1$$ at $$a$$, $$0$$ elsewhere | [Supervised fine-tuning](sft#the-gradient) |

## Other policies

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\pi_{\text{ref}}$$ | a fixed *reference* model, usually the starting point of training | [Entropy, cross-entropy, and KL](entropy-kl#kl-between-two-models-token-by-token) |
| $$\pi_D$$ | the *demonstrator*: the policy that wrote the training responses | [Supervised fine-tuning](sft#what-sft-learns-the-demonstrator) |
| $$\pi_{\text{SFT}}$$ | the model after supervised fine-tuning | [Supervised fine-tuning](sft#what-sft-learns-the-demonstrator) |

## Sampling

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\kappa$$ | the sampling *temperature*: the logits are divided by $$\kappa$$ before the softmax | [Sampling a response](sampling#decoding-settings-change-the-distribution) |
| $$k$$, $$p$$ | top-$$k$$ keeps the $$k$$ most likely tokens; top-$$p$$ keeps the smallest set whose probabilities add up to $$p$$ | [Sampling a response](sampling#decoding-settings-change-the-distribution) |

## Probability and information

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\E[f(X)]$$ | the expectation (average) of $$f(X)$$; $$\E_{\bm a\sim\pit}$$ averages over responses sampled from $$\pit$$ | [Monte Carlo estimates](monte-carlo#the-expectation-of-a-function) |
| $$\Var(X)$$ | the variance of $$X$$; $$\sigma$$ is its square root, the standard deviation | [Monte Carlo estimates](monte-carlo#the-law-of-large-numbers) |
| $$\mu,\ \hat\mu$$ | a true value, and an estimate of it from samples | [Bias and variance](bias-variance#estimators) |
| $$\mathrm{MSE}(\hat\mu)$$ | the mean squared error of an estimate: squared bias plus variance | [Bias and variance](bias-variance#bias-variance-and-the-error) |
| $$n$$ | the number of samples in an estimate | [Monte Carlo estimates](monte-carlo#the-law-of-large-numbers) |
| $$H(p)$$ | the entropy of distribution $$p$$: how spread out it is | [Entropy, cross-entropy, and KL](entropy-kl#definitions) |
| $$\mathrm{CE}(p,q)$$ | the cross-entropy of $$q$$ on data from $$p$$ | [Entropy, cross-entropy, and KL](entropy-kl#definitions) |
| $$\KL(p\,\Vert\,q)$$ | the KL divergence from $$p$$ to $$q$$: how different they are; not symmetric | [Entropy, cross-entropy, and KL](entropy-kl#definitions) |

## Training

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\mathcal D$$ | a dataset of (prompt, response) pairs | [Supervised fine-tuning](sft#the-loss) |
| $$\mathcal L(\theta)$$ | a loss to minimize; $$\mathcal L_{\text{SFT}}$$ is the SFT loss, and a policy gradient is implemented as a [surrogate loss](pg-implement#eq:pg-loss) | [Supervised fine-tuning](sft#the-loss) |
| $$R(s_0,\bm a)$$ | the reward of response $$\bm a$$ to prompt $$s_0$$: a score from a checker, a person or a learned model | [Three kinds of signal](sft-and-rejection-sampling#three-kinds-of-signal) |
| $$J(\pi)$$ | a policy's expected reward, averaged over prompts and its responses; in Part II, its expected [return](pg-derive#the-goal) | [Supervised fine-tuning](sft#prop:sft-ceiling) |

## Rewards and policy gradients

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\mu_a$$, $$\mu(s,a)$$ | the mean reward of action (answer) $$a$$, in state $$s$$ | [When the reward is noisy](policy-gradient#when-the-reward-is-noisy) |
| $$\mathrm{Reg}$$, $$\Delta_a$$ | regret: reward lost relative to always choosing the best action; $$\Delta_a$$ is the gap of action $$a$$ | [Exploration](exploration#learning-while-earning) |
| $$\grad\log\pit(a)$$ | the *score*: the gradient of a log-probability | [The policy gradient](policy-gradient#lem:score) |
| $$b$$, $$b(s)$$ | a baseline subtracted from the reward; [$$b(s_t)$$](state-baselines#eq:pg-baseline) may depend on the state | [Baselines](pg-baselines) |
| $$\eta$$ | a step size (learning rate) | [Baselines](pg-baselines#eq:gradient-bandit) |
| $$\pi_b$$ | the *behavior policy* that produced the samples: a logging system, or a sampler that differs from the trainer | [Many prompts](many-prompts#evaluating-one-policy-with-anothers-samples) |
| $$d(s)$$ | the distribution states (prompts) are drawn from | [Many prompts](many-prompts#the-contextual-bandit) |

## Staying close to the starting model

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\beta$$ | the KL coefficient: the price of one nat of drift, in units of reward | [The KL-regularized objective](kl-objective#eq:kl-rl) |
| $$\pi^\star$$, $$Z(s_0)$$ | the optimal KL-regularized policy, and its normalizer | [Where the objective ends up](kl-optimum#prop:kl-optimum) |
| $$k_1$$, $$k_3$$ | two per-token estimators of the KL to the reference | [Estimating the KL](kl-estimators#eq:k1k3) |
| $$\tilde R$$ | the KL-shaped reward $$R-\beta\sum_tk_1$$ | [The basic RL loop](basic-loop#eq:shaped-reward) |
| $$\hat A$$ | an advantage: how much better a sample did than its baseline | [The basic RL loop](basic-loop#the-loop) |

## GRPO

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$G$$, $$\bar R$$, $$\hat\sigma$$ | group size, and the mean and standard deviation of a group's rewards | [GRPO](grpo#what-grpo-changes-in-the-loop) |
| $$\pi_{\theta_{\text{old}}}$$, $$\epsilon$$ | the policy that generated a batch, and the clip range of the ratio $$\pit/\pi_{\theta_{\text{old}}}$$ | [GRPO](grpo#reusing-a-batch-the-ratio-and-the-clip) |

## Preferences

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$r_\phi$$ | a reward model with parameters $$\phi$$, learned from comparisons | [The reward model](reward-model#what-the-reward-model-is) |
| $$\bm a_w$$, $$\bm a_l$$ | the preferred ("winning") and the other ("losing") response of a comparison | [The reward model](reward-model#what-the-reward-model-is) |
| $$\sigma$$ | the logistic sigmoid, $$1/(1+e^{-x})$$ | [The reward model](reward-model#eq:sigmoid) |
| $$\hat r_\theta$$ | DPO's implicit reward, $$\beta\log(\pit/\pi_{\text{ref}})$$ | [DPO](dpo#the-derivation) |
| $$V_\psi$$ | a critic: predicts the reward from a partial response | [The cost of RLHF](rlhf-cost#the-cast) |
| $$\pi_{\text{teacher}}$$ | the strong model a student is distilled from | [Distillation](distillation) |
| pass@$$N$$ | the probability that at least one of $$N$$ samples is correct | [Best-of-N](best-of-n#eq:pass-at-n) |

## Many steps

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$\tau$$ | a trajectory: the states, actions and rewards of one episode | [The MDP](mdp#the-agentenvironment-loop) |
| $$P(s'\given s,a)$$, $$\rho_0$$ | the transition distribution, and the distribution of the first state | [The MDP](mdp#def:mdp) |
| $$r_t$$ | the reward at step $$t$$ | [The MDP](mdp#the-agentenvironment-loop) |
| $$\gamma$$ | the discount | [Return](return#the-return) |
| $$R(\tau)$$, $$\hat R_t$$ | the return of a trajectory, and the reward-to-go from step $$t$$ | [Return](return#eq:rtg) |
| $$V^\pi$$, $$Q^\pi$$, $$A^\pi$$ | state value, action value and advantage | [Values](values#three-definitions) |
| $$\delta_t$$ | the TD error $$r_t+\gamma V(s_{t+1})-V(s_t)$$ | [The Bellman equation](bellman#eq:td-error) |
| $$\Phi_t$$ | the weight on the score of $$a_t$$ in a policy gradient | [All weights aim at the advantage](advantage-forms#eq:pg-general) |

## Critics and trust regions

| Symbol | Meaning | Defined in |
|:--|:--|:--|
| $$y_t$$, $$y^{(n)}_t$$ | a critic's regression target, and the $$n$$-step target | [Training the critic](critic-targets#eq:nstep) |
| $$\lambda$$ | the GAE parameter: how much the advantage trusts the critic | [GAE](gae#eq:gae) |
| $$\text{end}_t$$ | $$1$$ if the episode terminated at step $$t$$ | [The actor–critic loop](a2c#the-algorithm) |
| $$\rho_t$$ | the ratio $$\pit(a_t\given s_t)/\pi_{\theta_{\text{old}}}(a_t\given s_t)$$ | [Step size](step-size#eq:surrogate) |
| $$L_\pi(\pi')$$ | the surrogate objective | [Step size](step-size#eq:surrogate) |
| $$F$$ | the Fisher information matrix | [Natural gradient and TRPO](trpo#eq:kl-fisher) |
| $$\bar\rho_t$$, $$c$$ | a truncated importance weight $$\min(\rho_t,c)$$ and its cap | [Truncated importance weights](truncated-is#eq:truncated-is) |
| $$\pi_{\text{prox}}$$ | the trainer's policy just before an update, used for the clip | [Asynchronous RL](async-rl#which-policy-is-old) |

Logarithms are natural logarithms, so entropy, cross-entropy and KL are in nats. A few letters are reused locally, and each page says which meaning it uses: $$p$$ is a generic distribution on [Entropy, cross-entropy, and KL](entropy-kl), a success rate on the estimation pages, and the top-$$p$$ threshold when sampling; $$\sigma$$ is a standard deviation, or the sigmoid where a page says so; and $$\rho_t$$ is an importance ratio, while $$\rho_0$$ is the distribution of the first state. Other letters keep one meaning: $$T$$ is always a length, $$\tau$$ a trajectory and $$\kappa$$ a temperature.
