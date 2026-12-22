#%% md
# Practice: The policy gradient, baselines and exploration

Companion to the chapter *The Policy Gradient*: [the log-derivative trick and REINFORCE](https://machinelearningcoban.com/posttrainingllm/policy-gradient), [baselines](https://machinelearningcoban.com/posttrainingllm/pg-baselines), [rejection sampling as a policy gradient](https://machinelearningcoban.com/posttrainingllm/rs-policy-gradient), [exploration](https://machinelearningcoban.com/posttrainingllm/exploration) and [many prompts](https://machinelearningcoban.com/posttrainingllm/many-prompts).

Most of this notebook runs on the running example, where the "model" is a softmax over three whole answers to the discount prompt: A (\$25, correct), B (\$24), C (\$16). With logits $\theta=(\theta_A,\theta_B,\theta_C)$, $\pi_\theta(a)=e^{\theta_a}/\sum_b e^{\theta_b}$, starting at the SFT policy $(0.5,0.3,0.2)$. Every number the pages compute by hand, you compute here with your own functions. Section 3 moves to the real model: your REINFORCE loss on Qwen2.5-0.5B's own GSM8K samples.

| # | You implement | Page |
|:--|:--|:--|
| 1 | `softmax`, `softmax_score`: $\pi_\theta$ and the score $\nabla_\theta\log\pi_\theta(a)=e_a-\pi_\theta$ | [The score of a softmax policy](https://machinelearningcoban.com/posttrainingllm/policy-gradient#the-score-of-a-softmax-policy) |
| 2 | `exact_gradient`: $\partial J/\partial\theta_k=\pi_\theta(k)(\mu_k-J)$ | [The exact gradient](https://machinelearningcoban.com/posttrainingllm/policy-gradient#the-exact-gradient-for-a-softmax) |
| 3 | `reinforce_step`: one REINFORCE update, with an optional baseline | [REINFORCE](https://machinelearningcoban.com/posttrainingllm/policy-gradient#reinforce) |
| 4 | `gradient_estimates`, `total_variance`: how much a baseline reduces the noise | [How much a baseline reduces the noise](https://machinelearningcoban.com/posttrainingllm/pg-baselines#how-much-a-baseline-reduces-the-noise) |
| 5 | `optimal_baseline`: the variance-minimizing constant $b^\star$ | [The best constant baseline](https://machinelearningcoban.com/posttrainingllm/pg-baselines#the-best-constant-baseline) |
| 6 | `reinforce_loss`, `filtered_sft_loss`: the two losses on a real language model | [Rejection sampling is a policy gradient](https://machinelearningcoban.com/posttrainingllm/rs-policy-gradient#the-same-computation-written-two-ways) |
| 7 | `update_mean`: the running average of an arm's rewards | [Estimating an arm's mean](https://machinelearningcoban.com/posttrainingllm/exploration#estimating-an-arms-mean) |
| 8 | `regret`: reward lost relative to always choosing the best arm | [Learning while earning](https://machinelearningcoban.com/posttrainingllm/exploration#learning-while-earning) |
| 9 | `epsilon_greedy`, `ucb_scores`: two classic ways to explore | [Exploration](https://machinelearningcoban.com/posttrainingllm/exploration#the-race) |
| 10 | `ips_estimate`: evaluating one policy with another's samples | [Evaluating one policy with another's samples](https://machinelearningcoban.com/posttrainingllm/many-prompts#evaluating-one-policy-with-anothers-samples) |

**Runtime:** under a minute on an M1 Max; Section 3 loads the SFT model (peak memory about 10 GB). It uses the samples saved by `rejection_sampling` (if they are missing it draws a few).

#%%
import os, sys, math, json
sys.path[:0] = [os.path.abspath(p) for p in (".", "..")]   # the folder with common, utils and tests
import numpy as np
import matplotlib.pyplot as plt
import tests

np.set_printoptions(precision=3, suppress=True)
mu_noisy = np.array([0.7, 0.5, 0.2])     # thumbs-up rates of A, B, C (the noisy running example)
R_key = np.array([1.0, 0.0, 0.0])        # the answer key: only A is correct
pi_sft = np.array([0.5, 0.3, 0.2])

#%% md
## 1. The policy gradient

We want to raise $J(\theta)=\mathbb E_{a\sim\pi_\theta}[R]=\sum_a\pi_\theta(a)\mu_a$. The log-derivative trick gives

$$\nabla_\theta J=\mathbb E_{a\sim\pi_\theta}\big[R\,\nabla_\theta\log\pi_\theta(a)\big],$$

and for a softmax the score is $\nabla_\theta\log\pi_\theta(a)=e_a-\pi_\theta$ ($e_a$ is the one-hot vector of $a$).

### Exercise 1: `softmax` and `softmax_score`

Subtract the maximum logit before exponentiating (it does not change the result, and avoids overflow).

#%%
def softmax(theta):
    """theta: (K,) logits. Returns (K,) probabilities."""
    ### START CODE HERE ### (≈ 2 lines)
    e = np.exp(theta - theta.max())  #>> e = None
    pi = e / e.sum()  #>> pi = None
    ### END CODE HERE ###
    return pi


def softmax_score(pi, a):
    """pi: (K,) probabilities, a: int. Returns the (K,) score e_a - pi."""
    ### START CODE HERE ### (≈ 1 line)
    score = np.eye(len(pi))[a] - pi  #>> score = None
    ### END CODE HERE ###
    return score

#%%
tests.test_softmax_score(softmax, softmax_score)
for a, name in enumerate("ABC"):
    print(f"e_{name} - pi = {softmax_score(pi_sft, a)}")
print("average score under pi:", sum(pi_sft[a] * softmax_score(pi_sft, a) for a in range(3)), "(always zero)")

#%% md
### Exercise 2: `exact_gradient`

For a softmax policy the expected update has a closed form: $\dfrac{\partial J}{\partial\theta_k}=\pi_\theta(k)\big(\mu_k-J(\theta)\big)$. Answer $k$'s logit rises exactly when $k$ beats the policy's own average.

#%%
def exact_gradient(pi, mu):
    """pi: (K,) policy, mu: (K,) mean rewards. Returns the (K,) gradient of J = sum_a pi(a) mu(a) w.r.t. the logits."""
    ### START CODE HERE ### (≈ 2 lines)
    J = pi @ mu  #>> J = None
    grad = pi * (mu - J)  #>> grad = None
    ### END CODE HERE ###
    return grad

#%%
tests.test_exact_gradient(exact_gradient, softmax_score)
print("answer key:", exact_gradient(pi_sft, R_key), "  noisy example:", exact_gradient(pi_sft, mu_noisy))

#%% md
### Exercise 3: `reinforce_step`

REINFORCE: sample $a\sim\pi_\theta$, observe $r$, and step $\theta\leftarrow\theta+\eta\,(r-b)\,(e_a-\pi_\theta)$. With $b=0$ this is plain REINFORCE; with $b$ the mean reward it is the [*gradient bandit*](https://machinelearningcoban.com/posttrainingllm/pg-baselines#eq:gradient-bandit). Use your `softmax` and `softmax_score`.

#%%
def reinforce_step(theta, a, r, eta, b=0.0):
    """One REINFORCE update of the logits theta after sampling arm a and observing reward r. Returns new theta."""
    ### START CODE HERE ### (≈ 2 lines)
    pi = softmax(theta)  #>> pi = None
    new_theta = theta + eta * (r - b) * softmax_score(pi, a)  #>> new_theta = None
    ### END CODE HERE ###
    return new_theta

#%%
tests.test_reinforce_step(reinforce_step)

# The page's run: 2,000 noisy thumbs, starting at the SFT policy, no baseline.
rng = np.random.default_rng(0)
theta = np.log(pi_sft)
for step in range(2000):
    pi = softmax(theta)
    a = rng.choice(3, p=pi)                # sample an answer
    r = float(rng.random() < mu_noisy[a])  # thumbs-up or not
    theta = reinforce_step(theta, a, r, eta=0.1)
print("policy after 2,000 steps:", softmax(theta), "  (page: [0.99 0.01 0.  ])")

#%% md
## 2. Baselines

Subtracting a constant $b$ from the reward leaves the expected update unchanged (the score averages to zero) but changes how much single estimates scatter. With $R=(1,0,0)$ and $\pi=(0.5,0.3,0.2)$, each sampled answer $a$ gives one gradient estimate $g_a=(R_a-b)(e_a-\pi)$. The **total variance** is the sum over the $K$ components of their variance under $a\sim\pi$:

$$\mathrm{TotVar}=\sum_a\pi(a)\,\big\|g_a-\bar g\big\|^2,\qquad \bar g=\sum_a\pi(a)\,g_a.$$

### Exercise 4: `gradient_estimates` and `total_variance`

#%%
def gradient_estimates(pi, R, b):
    """Returns a (K, K) array whose row a is the one-sample estimate (R[a] - b) * (e_a - pi)."""
    ### START CODE HERE ### (≈ 2 lines)
    scores = np.eye(len(pi)) - pi  #>> scores = None   # row a: e_a - pi
    g = (R - b)[:, None] * scores  #>> g = None
    ### END CODE HERE ###
    return g


def total_variance(pi, g):
    """pi: (K,), g: (K, K) estimates (row a has probability pi[a]). Returns sum of the per-component variances."""
    ### START CODE HERE ### (≈ 2 lines)
    mean = pi @ g  #>> mean = None
    var = float((pi @ (g - mean) ** 2).sum())  #>> var = None
    ### END CODE HERE ###
    return var

#%%
tests.test_gradient_variance(gradient_estimates, total_variance)
for b in [0.0, 0.5, 0.31]:
    g = gradient_estimates(pi_sft, R_key, b)
    print(f"b = {b:.2f}: mean {pi_sft @ g}, total variance {total_variance(pi_sft, g):.3f}")

#%% md
### Exercise 5: `optimal_baseline`

The variance is a quadratic in $b$, minimized at $b^\star=\dfrac{\mathbb E\big[R\,\|\psi(a)\|^2\big]}{\mathbb E\big[\|\psi(a)\|^2\big]}$ with $\psi(a)=e_a-\pi$: an average reward weighted by the squared length of each answer's score.

#%%
def optimal_baseline(pi, R):
    """Returns b* for a softmax policy pi with rewards R (both (K,))."""
    ### START CODE HERE ### (≈ 2 lines)
    sq = ((np.eye(len(pi)) - pi) ** 2).sum(1)  #>> sq = None   # ||e_a - pi||^2 for each a
    b_star = float((pi * R * sq).sum() / (pi * sq).sum())  #>> b_star = None
    ### END CODE HERE ###
    return b_star

#%%
tests.test_optimal_baseline(optimal_baseline)
b_star = optimal_baseline(pi_sft, R_key)
bs = np.linspace(-0.5, 1.5, 81)
plt.figure(figsize=(5, 3.2))
plt.plot(bs, [total_variance(pi_sft, gradient_estimates(pi_sft, R_key, b)) for b in bs])
plt.axvline(b_star, ls="--", c="k", lw=1); plt.axvline(pi_sft @ R_key, ls=":", c="r", lw=1)
plt.xlabel("baseline b"); plt.ylabel("total variance"); plt.title(f"b* = {b_star:.3f} (dashed), J = 0.5 (dotted)")
plt.tight_layout(); plt.show()

#%% md
**Without a baseline, positive rewards lock in.** The page runs the gradient bandit on 10 arms whose means are drawn around an offset $c\in\{+4,0,-4\}$, with unit reward noise, $\eta=0.1$, 200 runs, with $b=0$ or $b$ the running mean reward. The code below is vectorized over runs (one row per run) and does the same update as your `reinforce_step`.

#%%
def run_lockin(offset, use_baseline, runs=200, steps=1000, K=10, eta=0.1, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(offset, 1.0, (runs, K))
    best = mu.argmax(1)
    theta, avg = np.zeros((runs, K)), np.zeros(runs)
    hit = np.zeros(steps)
    for t in range(steps):
        pi = np.exp(theta - theta.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
        a = (pi.cumsum(1) > rng.random((runs, 1))).argmax(1)
        r = rng.normal(mu[np.arange(runs), a], 1.0)
        b = avg if use_baseline else 0.0
        theta += eta * (r - b)[:, None] * (np.eye(K)[a] - pi)
        avg += (r - avg) / (t + 1)
        hit[t] = (a == best).mean()
    return hit

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for ax, c in zip(axes, [4, 0, -4]):
    for use_b in [True, False]:
        hit = run_lockin(c, use_b)
        ax.plot(np.convolve(hit, np.ones(20) / 20, "valid"), label=f"{'with' if use_b else 'no'} baseline")
        print(f"rewards centered at {c:+d}, {'with' if use_b else 'no  '} baseline: "
              f"P(best arm) over the last 100 rounds = {hit[-100:].mean():.1%}")
    ax.set_title(f"rewards centered at {c:+d}"); ax.set_xlabel("round")
axes[0].set_ylabel("P(best arm)"); axes[0].legend(); plt.tight_layout(); plt.show()

#%% md
## 3. Rejection sampling is a policy gradient, on the real model

For a language model the "arm" is a whole response $\mathbf a$, and $\log\pi_\theta(\mathbf a\mid s_0)=\sum_t\log\pi_\theta(a_t\mid s_t)$. Given a group of $N$ responses to one prompt with summed log-probabilities `logp_seq` (shape `(N,)`) and rewards `R`:

- **REINFORCE** with baseline $b$: `loss = -mean((R - b) * logp_seq)`; its gradient is the estimate $\frac1N\sum_i(R_i-b)\nabla\log\pi_\theta(\mathbf a_i\mid s_0)$ (with a minus sign, because we minimize).
- **Rejection sampling** = SFT on the kept responses: the mean of $-\log\pi_\theta$ over the responses with $R=1$.

### Exercise 6: `reinforce_loss` and `filtered_sft_loss`

`R` is a float tensor of 0s and 1s; assume at least one response passed.

#%%
def reinforce_loss(logp_seq, R, b=0.0):
    """logp_seq: (N,) summed log-probs of N responses; R: (N,) rewards; b: baseline. Returns a scalar tensor."""
    ### START CODE HERE ### (≈ 1 line)
    loss = -((R - b) * logp_seq).mean()  #>> loss = None
    ### END CODE HERE ###
    return loss


def filtered_sft_loss(logp_seq, R):
    """SFT loss on the kept (R = 1) responses: mean of -logp_seq over them. Returns a scalar tensor."""
    ### START CODE HERE ### (≈ 1 line)
    loss = -(logp_seq * R).sum() / R.sum()  #>> loss = None
    ### END CODE HERE ###
    return loss

#%%
tests.test_reinforce_losses(reinforce_loss, filtered_sft_loss)

#%% md
Now the check on Qwen2.5-0.5B. We take one GSM8K problem from the `rejection_sampling` notebook where between 2 and 6 of the 8 samples passed, compute the gradient of both losses with respect to the last transformer block, and compare. [The proposition on the page](https://machinelearningcoban.com/posttrainingllm/rs-policy-gradient#prop:filtered-sft) says they point the same way, and the REINFORCE gradient is $K/N$ times the SFT one ($K$ responses kept out of $N$).

#%%
import torch
from utils import *
tok = load_tokenizer()
model = load_model(sft_checkpoint()); model.eval()
path = os.path.join(PRACTICE_DATA, "rs_samples.json")
if os.path.exists(path):
    samples = json.load(open(path))
else:  # rejection_sampling not run yet: draw a few samples now
    train, _ = load_gsm8k()
    samples = []
    for i in RS_IDX[:20]:
        comps = [truncate(c) for c in generate(model, tok, [format_prompt(train[i]["question"])] * 8, temperature=1.0)]
        samples.append({"question": train[i]["question"], "completions": comps,
                        "rewards": [answer_key(c, train[i]["answer"]) for c in comps]})
s = next(s for s in samples if 2 <= sum(s["rewards"]) <= 6)
N, K = len(s["rewards"]), sum(s["rewards"])
R = torch.tensor(s["rewards"], dtype=torch.float32, device=DEVICE)
params = list(model.model.layers[-1].parameters())

def flat_grad(loss):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])

def logp_seq():
    ids, attn, mask, P = encode_pairs(tok, [format_prompt(s["question"])] * N, s["completions"])
    return (response_logprobs(model, ids, attn, P) * mask).sum(1)       # (N,) log pi(a | s_0)

g_rs = flat_grad(filtered_sft_loss(logp_seq(), R))
g_pg = flat_grad(reinforce_loss(logp_seq(), R))
g_bl = flat_grad(reinforce_loss(logp_seq(), R, b=R.mean()))
cos = torch.nn.functional.cosine_similarity
print(f"K = {K} of N = {N} samples passed")
print(f"cosine(RS gradient, REINFORCE gradient)          = {cos(g_rs, g_pg, dim=0).item():.6f}")
print(f"|REINFORCE gradient| / |RS gradient|              = {(g_pg.norm() / g_rs.norm()).item():.4f}   (K/N = {K/N:.4f})")
print(f"cosine(RS gradient, REINFORCE with mean baseline) = {cos(g_rs, g_bl, dim=0).item():.3f}   (a different direction)")
memory("after the gradient check")
del model, g_rs, g_pg, g_bl; free_memory()

#%% md
The baseline changes the direction: the failed samples now get a negative weight and are pushed down, which rejection sampling never does.

#%% md
## 4. Exploration

This section follows [Exploration: learning only from what you sample](https://machinelearningcoban.com/posttrainingllm/exploration). It leaves the policy gradient for a moment: estimate how good each answer is, then show the best one.

Each answer $a$ has an unknown mean reward $\mu_a$; showing it yields a random thumbs-up $r\in\{0,1\}$. After $n$ rewards from one arm, the average can be kept up to date with one number:

$$\hat\mu_n=\hat\mu_{n-1}+\frac1n\big(r_n-\hat\mu_{n-1}\big).$$

### Exercise 7: `update_mean`

#%%
def update_mean(mu_hat, n, r):
    """mu_hat: average of the first n-1 rewards; r: the n-th reward. Returns the average of all n."""
    ### START CODE HERE ### (≈ 1 line)
    new = mu_hat + (r - mu_hat) / n  #>> new = None
    ### END CODE HERE ###
    return new

#%%
tests.test_update_mean(update_mean)
m = 0.0
for n, r in enumerate([1, 0, 1], start=1):
    m = update_mean(m, n, r)
    print(f"after reward {n} (r = {r}): mu_hat = {m:.3f}")

#%% md
How noisy is the average? Its standard error after 4 shows of A is $\sqrt{0.7\cdot0.3/4}=0.23$, more than the 0.2 gap between A and B. And picking the *largest* of three averages is biased upward (the page computes 0.88 instead of 0.7 for one show each). Both checked by simulation:

#%%
rng = np.random.default_rng(0)
shows = rng.random((100_000, 4)) < mu_noisy[0]
print(f"std of A's average after 4 shows: {shows.mean(1).std():.3f}   (formula 0.229)")
one_each = rng.random((100_000, 3)) < mu_noisy
print(f"mean of the largest single thumb: {one_each.max(1).mean():.3f}   (true best mean 0.7; page 0.88)")

#%% md
A learner that chooses arm $a$ $N(a)$ times is scored by its **regret**, the reward lost relative to always choosing the best arm:

$$\mathrm{Reg}=\sum_a\Delta_a\,N(a),\qquad \Delta_a=\max_b\mu_b-\mu_a.$$

### Exercise 8: `regret`

#%%
def regret(counts, mu):
    """counts: (K,) number of times each arm was chosen; mu: (K,) mean rewards. Returns the regret (float)."""
    ### START CODE HERE ### (≈ 2 lines)
    gaps = mu.max() - mu  #>> gaps = None
    reg = float((gaps * counts).sum())  #>> reg = None
    ### END CODE HERE ###
    return reg

#%%
tests.test_regret(regret)
print("regret of showing A, B, C 80, 15, 5 times:", regret(np.array([80, 15, 5]), mu_noisy))

#%% md
### The race

A race on the noisy running example, $\mu=(0.7,0.5,0.2)$, 500 rounds, averaged over 2,000 runs (vectorized: one row per run). The gradient bandit starts from the SFT policy; the others start knowing nothing.

### Exercise 9: `epsilon_greedy` and `ucb_scores`

Both work on a whole batch of runs at once: `mu_hat` and `counts` have shape `(runs, K)`.

- **$\varepsilon$-greedy**: with probability $\varepsilon$ a uniformly random arm, otherwise the arm with the largest average. Use `rng.random(runs) < eps` to decide which runs explore and `rng.integers(K, size=runs)` for the random arms.
- **UCB1** ([upper confidence bounds](https://machinelearningcoban.com/posttrainingllm/bandits#upper-confidence-bounds)): the score of an arm is $\hat\mu_a+\sqrt{2\ln t/N(a)}$, where $t$ is the round number (counting from 1). The caller picks the arm with the highest score.

#%%
def epsilon_greedy(mu_hat, eps, rng):
    """mu_hat: (runs, K). Returns (runs,) chosen arms."""
    runs, K = mu_hat.shape
    ### START CODE HERE ### (≈ 3 lines)
    greedy = mu_hat.argmax(1)  #>> greedy = None
    explore = rng.random(runs) < eps  #>> explore = None
    arms = np.where(explore, rng.integers(K, size=runs), greedy)  #>> arms = None
    ### END CODE HERE ###
    return arms


def ucb_scores(mu_hat, counts, t):
    """mu_hat, counts: (runs, K), every count >= 1; t: round number >= 1. Returns (runs, K) UCB1 scores."""
    ### START CODE HERE ### (≈ 1 line)
    scores = mu_hat + np.sqrt(2 * np.log(t) / counts)  #>> scores = None
    ### END CODE HERE ###
    return scores

#%%
tests.test_exploration(epsilon_greedy, ucb_scores)

def race(method, mu=mu_noisy, runs=2000, T=500, seed=0):
    rng = np.random.default_rng(seed)
    K = len(mu); rows = np.arange(runs)
    sums, counts = np.zeros((runs, K)), np.zeros((runs, K))
    theta, avg = np.tile(np.log(pi_sft), (runs, 1)), np.zeros(runs)
    chosen = np.zeros((runs, T), dtype=int)
    for t in range(T):
        mu_hat = sums / np.maximum(counts, 1)
        if method in ("greedy", "eps", "ucb") and t < K:
            a = np.full(runs, t)                               # try each arm once first
        elif method == "greedy":
            a = mu_hat.argmax(1)
        elif method == "eps":
            a = epsilon_greedy(mu_hat, 0.1, rng)
        elif method == "ucb":
            a = ucb_scores(mu_hat, counts, t + 1).argmax(1)
        elif method == "thompson":                             # Beta(1 + successes, 1 + failures) beliefs
            a = rng.beta(1 + sums, 1 + counts - sums).argmax(1)
        else:                                                  # gradient bandit: REINFORCE, running-mean baseline
            pi = np.exp(theta - theta.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
            a = (pi.cumsum(1) > rng.random((runs, 1))).argmax(1)
        r = (rng.random(runs) < mu[a]).astype(float)
        if method == "gradient":
            theta += 0.2 * (r - avg)[:, None] * (np.eye(K)[a] - pi)
            avg += (r - avg) / (t + 1)
        sums[rows, a] += r; counts[rows, a] += 1; chosen[:, t] = a
    shows = np.stack([(chosen == k).sum(1) for k in range(K)], 1).mean(0)
    return regret(shows, mu), shows, (chosen[:, -50:] == 0).mean()

print(f"{'method':18s} {'regret':>7s}   shows of A / B / C   P(A), last 50")
for m, name in [("greedy", "greedy"), ("eps", "eps-greedy (0.1)"), ("ucb", "UCB1"), ("thompson", "Thompson"),
                ("gradient", "gradient bandit")]:
    reg, shows, pa = race(m)
    print(f"{name:18s} {reg:7.1f}   {shows[0]:4.0f} / {shows[1]:3.0f} / {shows[2]:3.0f}      {pa:.2f}")

#%% md
Compare with [the page's table](https://machinelearningcoban.com/posttrainingllm/exploration#the-race) (greedy 37.8, $\varepsilon$-greedy 20.5, UCB1 31.3, Thompson 10.8, gradient bandit 16.4; your numbers differ a little with the random seed and the gradient bandit's step size). The per-answer methods need the same answer to come up again and again; a language model essentially never writes the same response twice, which is why the policy gradient is the method that carries over.

## 5. Many prompts, and evaluating one policy with another's samples

Logged data came from a behavior policy $\pi_b$. The value of a new policy $\pi$ can be estimated from it by **inverse propensity scoring**:

$$\hat J_{\text{IPS}}(\pi)=\frac1n\sum_{i=1}^n\frac{\pi(a_i\mid s_i)}{\pi_b(a_i\mid s_i)}\,r_i.$$

### Exercise 10: `ips_estimate`

`pi_new` and `pi_b` are arrays of shape `(n_states, K)`; `states`, `actions`, `rewards` are the `n` logged rounds.

#%%
def ips_estimate(pi_new, pi_b, states, actions, rewards):
    """Returns the IPS estimate (float) of pi_new's expected reward from data logged under pi_b."""
    ### START CODE HERE ### (≈ 2 lines)
    w = pi_new[states, actions] / pi_b[states, actions]  #>> w = None   # importance weights
    est = float((w * rewards).mean())  #>> est = None
    ### END CODE HERE ###
    return est

#%%
tests.test_ips_estimate(ips_estimate)

# The page's example: pi_b = (0.8, 0.2), new policy (0.2, 0.8), success rates (0.3, 0.5): true value 0.46.
rng = np.random.default_rng(0)
pi_b, pi_new, mu2 = np.array([[0.8, 0.2]]), np.array([[0.2, 0.8]]), np.array([0.3, 0.5])
ests = []
for _ in range(2000):
    a = (rng.random(200) < pi_b[0, 1]).astype(int)
    r = (rng.random(200) < mu2[a]).astype(float)
    ests.append(ips_estimate(pi_new, pi_b, np.zeros(200, int), a, r))
print(f"IPS from 200 logged rounds: mean {np.mean(ests):.3f} (true 0.46), std {np.std(ests):.3f}")
print(f"naive average of the logged rewards: {0.8 * 0.3 + 0.2 * 0.5:.2f} (the behavior policy's own value)")

#%% md
Finally [the contextual bandit](https://machinelearningcoban.com/posttrainingllm/many-prompts#one-baseline-per-prompt): three contexts (frequencies 0.5, 0.3, 0.2) and four actions. A context-blind softmax policy (one logit vector, one mean baseline) against a contextual one (one logit vector and one mean baseline per context), 3,000 rounds, 100 runs.

#%%
mu_ctx = np.array([[1.0, 0.6, 0.3, 0.2], [0.3, 0.9, 0.5, 0.3], [0.2, 0.3, 0.4, 0.8]])
d = np.array([0.5, 0.3, 0.2])
print(f"best single action earns {(d @ mu_ctx).max():.2f} per round; best action per context {d @ mu_ctx.max(1):.2f}")

def run_contextual(contextual, runs=100, T=3000, eta=0.1, seed=0):
    rng = np.random.default_rng(seed)
    S, K = mu_ctx.shape; rows = np.arange(runs)
    theta, avg, n = np.zeros((runs, S, K)), np.zeros((runs, S)), np.zeros((runs, S))
    reg = np.zeros(T)
    for t in range(T):
        s_true = (d.cumsum() > rng.random((runs, 1))).argmax(1)
        s = s_true if contextual else np.zeros(runs, int)        # a blind learner sees only context 0
        th = theta[rows, s]
        pi = np.exp(th - th.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
        a = (pi.cumsum(1) > rng.random((runs, 1))).argmax(1)
        r = (rng.random(runs) < mu_ctx[s_true, a]).astype(float)
        theta[rows, s] += eta * (r - avg[rows, s])[:, None] * (np.eye(K)[a] - pi)
        n[rows, s] += 1; avg[rows, s] += (r - avg[rows, s]) / n[rows, s]
        reg[t] = (mu_ctx[s_true].max(1) - mu_ctx[s_true, a]).mean()
    return reg

plt.figure(figsize=(5, 3.2))
for contextual in [False, True]:
    reg = run_contextual(contextual)
    plt.plot(reg.cumsum(), label="contextual" if contextual else "context-blind")
    print(f"{'contextual' if contextual else 'context-blind'}: loss per round over the last 500 rounds = "
          f"{reg[-500:].mean():.3f}")
plt.xlabel("round"); plt.ylabel("cumulative regret"); plt.legend(); plt.tight_layout(); plt.show()

#%% md
**What to look for.** The blind learner settles on one action and keeps losing about 0.30 per round; the contextual one, with a baseline per context, drives the loss toward zero. For a language model the context is the prompt, and "a baseline per prompt" is what GRPO (the `grpo` notebook) computes from a group of samples.
