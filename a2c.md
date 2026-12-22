---
layout: "section"
lang: "en"
title: "The actor–critic loop"
slug: "a2c"
permalink: "/a2c"
---

[Training the critic](critic-targets) gave us a way to learn $$V_\psi$$. Now we put it next to the policy and let the two learn together.

## Actor and critic

An *actor–critic* method has two learned functions:

-   the **actor** $$\pit(a\given s)$$, which acts;
-   the **critic** $$V_\psi(s)$$, which judges.

The actor follows the policy gradient in its [advantage form](advantage-forms#prop:q-form), and the critic supplies the advantage estimate. The simplest estimate is the TD error itself: with the true $$V^\pi$$, $$\E[\delta_t\given s_t,a_t]=r+\gamma\E[V^\pi(s_{t+1})]-V^\pi(s_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)$$, by the [Bellman equation](bellman#prop:bellman).

## The algorithm

**Advantage actor–critic (A2C).** Given an actor $$\pit$$, a critic $$V_\psi$$, a rollout length $$K$$, a discount $$\gamma$$ and a value weight $$c_V$$, repeat:

1.  **Roll out** $$K$$ steps with $$\pit$$, starting a new episode whenever one ends. Store $$(s_t,a_t,r_t,\text{end}_t)$$, where $$\text{end}_t=1$$ if the episode terminated at step $$t$$.
2.  **Advantage:** $$\hat A_t\gets r_t+\gamma(1-\text{end}_t)V_\psi(s_{t+1})-V_\psi(s_t)$$, the TD error.
3.  **Critic target:** $$y_t\gets\hat A_t+V_\psi(s_t)=r_t+\gamma(1-\text{end}_t)V_\psi(s_{t+1})$$.
4.  **Loss:** $$\mathcal L\gets-\frac1K\sum_t\hat A_t\log\pit(a_t\given s_t)+c_V\,\frac1K\sum_t\big(V_\psi(s_t)-y_t\big)^2$$, with $$\hat A_t$$ and $$y_t$$ detached.
5.  **Step:** one gradient step on $$\mathcal L$$, for both $$\theta$$ and $$\psi$$.

<div class="example" markdown="1">

**Example: one A2C update by hand**

The critic is still learning and predicts $$V_\psi(s_0)=0.4$$ and $$V_\psi(\text{after divide})=0.7$$ (true values $$0.5$$ and $$0.833$$). The rollout is "divide, $24", reward $$0$$, $$\gamma=1$$. The episode ends after the second token, so $$V(s_2)=0$$.

| token    | $$\delta_t=\hat A_t$$ | target $$y_t$$ | true $$A^\pi$$ | REINFORCE weight $$\hat R_t-V_\psi(s_t)$$ |
|:---------|:---------------------:|:--------------:|:--------------:|:-----------------------------------------:|
| "divide" |  $$0+0.7-0.4=+0.3$$   |    $$0.7$$     |   $$+0.33$$    |                 $$-0.4$$                  |
| "$24"    |   $$0+0-0.7=-0.7$$    |     $$0$$      |   $$-0.83$$    |                 $$-0.7$$                  |

-   **The TD error credits "divide"** although this rollout failed, because the critic expects responses that start with "divide" to do well.
-   **REINFORCE with the same critic as a baseline blames both tokens.**
-   **The critic moves toward its targets:** $$V_\psi(s_0)$$ up toward $$0.7$$, $$V_\psi(\text{after divide})$$ down toward $$0$$. Averaged over many rollouts they settle at the true $$0.5$$ and $$0.833$$.

</div>

## What changed from REINFORCE

Compared with [REINFORCE](reinforce#the-algorithm), two lines changed.

-   **The advantage.** $$\hat R_t-V_\psi(s_t)$$ became $$\delta_t$$: less noise, some bias ([critic targets](critic-targets)).
-   **The update schedule.** REINFORCE needs $$\hat R_t$$, so it waits for the episode to end. A2C needs only one step ahead, so it updates every $$K$$ steps, in the middle of an episode if need be. When episodes last thousands of steps, that is the difference between one update and hundreds.

The name: A3C ([Mnih and others 2016](#ref-mnih2016a3c)) ran many actors asynchronously, each sending gradients to a shared model; A2C is the synchronous version, which works as well and is simpler. "Advantage" refers to using $$\hat A_t$$ rather than $$\hat R_t$$ as the weight.

## Design choices

-   **One network or two?** The actor and critic can share a trunk, with a policy head and a value head, or be separate networks. Sharing saves compute and lets the critic's features help the policy, but the two losses push the same weights, so their relative scale matters. On small control tasks separate networks are the safe default. For language models the critic is usually a separate copy of the model with a scalar head ([the cast of RLHF](rlhf-cost#the-cast)).
-   **The value weight $$c_V$$.** With a shared trunk, $$c_V$$ (commonly $$0.5$$) sets the relative scale of the two losses. With separate networks it only rescales the critic's learning rate.
-   **The entropy bonus.** Many implementations subtract $$c_H\frac1K\sum_t\mathcal H\big(\pit(\cdot\given s_t)\big)$$ from the loss, where $$\mathcal H$$ is the entropy of the action distribution and $$c_H$$ is small, such as $$0.01$$. It slows the policy's collapse to a single action before the critic is any good. For language models it is rarely used; the [KL penalty](kl-objective) to $$\pi_{\text{ref}}$$ already keeps the policy spread out.
-   **Detach, again.** $$\hat A_t$$ and $$y_t$$ are constants. If the policy loss could move $$\psi$$, the critic would learn to make advantages large where $$\log\pit$$ is small, not to predict returns.

<div class="pitfall" markdown="1">

**Pitfall: a critic that learns too slowly**

If the critic lags, every $$\delta_t$$ carries its error, and the actor follows the error. Early in training this is unavoidable. Two remedies are common:

-   give the critic more gradient steps than the actor (PPO does this through its several passes over each batch);
-   pre-train the critic on rollouts of the initial policy before the actor starts moving, common in [PPO-RLHF](ac-llm#rewards-values-and-advantages-per-token).

</div>

<div class="keyidea" markdown="1">

**Key idea**

An actor–critic method weights each action by the critic's one-step judgment $$\delta_t$$ instead of the sampled return. It can update mid-episode and has less noise, at the cost of the critic's bias.

</div>

**The vanilla method.** A2C: roll out $$K$$ steps, weight each score by $$\delta_t$$, regress the critic on $$r_t+\gamma V_\psi(s_{t+1})$$, step both.

**Its limits.** The one-step advantage is only as good as the critic, and a value must travel backwards one state per update. The next page builds an advantage that uses as many real rewards as we like.

## References

Mnih, Volodymyr, Adria Puigdomenech Badia, Mehdi Mirza, Alex Graves, Timothy Lillicrap, Tim Harley, David Silver, and Koray Kavukcuoglu. 2016. "Asynchronous Methods for Deep Reinforcement Learning." In *International Conference on Machine Learning*.
{: #ref-mnih2016a3c .csl-entry}
