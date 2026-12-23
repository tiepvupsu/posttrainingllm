---
layout: "section"
lang: "en"
title: "Summary"
slug: "staying-close-summary"
permalink: "/staying-close-summary"
---

-   [The KL-regularized objective](kl-objective) is $$\E[R]-\beta\,\KL(\pit\,\Vert\,\pi_{\text{ref}})$$. The penalty prevents collapse, drift and reward hacking; $$\beta$$ is the exchange rate between reward and drift.

-   [SFT minimizes a forward KL](forward-reverse-kl), which is mass-covering; RL minimizes a reverse KL, which is mode-seeking. The direction follows from which distribution we can sample.

-   [The optimum](kl-optimum) is $$\pi^\star=\pi_{\text{ref}}e^{R/\beta}/Z$$: the reference reweighted toward high reward, never putting mass where the reference has none. On the running example it reaches accuracy $$0.73$$ at $$\beta=1$$ and $$0.95$$ at $$\beta=1/3$$.

-   [The KL is estimated](kl-estimators) from the policy's own samples, token by token. $$k_1$$ is the log-ratio; $$k_3$$ has the same mean and much lower variance.

-   [The basic loop](basic-loop) samples, scores with the $$k_1$$-shaped reward, subtracts a batch baseline and takes one policy-gradient step. $$k_1$$ belongs in the reward, not the loss. On the running example the loop converges to the closed form.
