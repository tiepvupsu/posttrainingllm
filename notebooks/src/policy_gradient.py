#%% md
# Practice: The policy gradient, baselines and exploration

Companion to the chapter *The Policy Gradient*: [Policy Gradient](https://machinelearningcoban.com/posttrainingllm/policy-gradient), [Baselines](https://machinelearningcoban.com/posttrainingllm/baselines), [Exploration in Policy Gradient](https://machinelearningcoban.com/posttrainingllm/exploration) and [Policy Gradient over Many Prompts](https://machinelearningcoban.com/posttrainingllm/many-prompts). The exercises follow the order of the pages.

Most of this notebook runs on the running example, where the "model" is a softmax over three whole answers to the discount prompt: A (\$25, correct), B (\$24), C (\$16). With logits $\theta=(\theta_A,\theta_B,\theta_C)$, $\pi_\theta(a)=e^{\theta_a}/\sum_b e^{\theta_b}$, starting at the SFT policy $(0.5,0.3,0.2)$. Every number the pages compute by hand, you compute here with your own functions. Section 2 moves to the real model: your REINFORCE loss on Qwen2.5-0.5B's own GSM8K samples.

| # | You implement | Page |
|:--|:--|:--|
| 1 | `softmax`, `softmax_score`: $\pi_\theta$ and the score $\nabla_\theta\log\pi_\theta(a)=e_a-\pi_\theta$ | [The score of a softmax policy](https://machinelearningcoban.com/posttrainingllm/policy-gradient#the-score-of-a-softmax-policy) |
| 2 | `exact_gradient`: $\partial J/\partial\theta_k=\pi_\theta(k)(\mu_k-J)$ | [The exact gradient for a softmax](https://machinelearningcoban.com/posttrainingllm/policy-gradient#the-exact-gradient-for-a-softmax) |
| 3 | `reinforce_step`: one REINFORCE update, with an optional baseline | [REINFORCE](https://machinelearningcoban.com/posttrainingllm/policy-gradient#reinforce) |
| 4 | `reinforce_loss`, `filtered_sft_loss`: the two losses on a real language model | [Rejection sampling as REINFORCE](https://machinelearningcoban.com/posttrainingllm/policy-gradient#rejection-sampling-as-reinforce) |
| 5 | `gradient_estimates`, `total_variance`: how much a baseline reduces the noise | [Noise reduction](https://machinelearningcoban.com/posttrainingllm/baselines#noise-reduction) |
| 6 | `optimal_baseline`: the variance-minimizing constant $b^\star$ | [The best constant baseline](https://machinelearningcoban.com/posttrainingllm/baselines#the-best-constant-baseline) |
| 7 | `miss_probability`, `entropy`: how much sampling explores, and when it stops | [Only sampled answers are reinforced](https://machinelearningcoban.com/posttrainingllm/exploration#only-sampled-answers-are-reinforced), [Entropy collapse](https://machinelearningcoban.com/posttrainingllm/exploration#entropy-collapse) |
| 8 | `prompt_weights`: one baseline per prompt | [One baseline per prompt](https://machinelearningcoban.com/posttrainingllm/many-prompts#one-baseline-per-prompt) |

Exercise 9 is optional: `ips_estimate` evaluates one policy with another's samples, using importance weights, a tool discussed in a later chapter.

**Runtime:** under a minute on an M1 Max; Section 2 loads the SFT model (peak memory about 10 GB). It uses the samples saved by `rejection_sampling` (if they are missing it draws a few).

#%%
import os, sys, math, json
sys.path[:0] = [os.path.abspath(p) for p in (".", "..")]   # the folder with common, utils and tests
import numpy as np
import matplotlib.pyplot as plt
import tests

np.set_printoptions(precision=3, suppress=True)
mu_noisy = np.array([0.7, 0.5, 0.2])     # the judge's pass rates for A, B, C (the noisy running example)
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

REINFORCE: sample $a\sim\pi_\theta$, observe $r$, and step $\theta\leftarrow\theta+\eta\,(r-b)\,(e_a-\pi_\theta)$. With $b=0$ this is plain REINFORCE. The *baseline* $b$ is the topic of Section 3; with $b$ the running mean reward, the update is called the [*gradient bandit algorithm*](https://machinelearningcoban.com/posttrainingllm/baselines#eq:gradient-bandit). Use your `softmax` and `softmax_score`.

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

# The run in the page's section "Noisy rewards": 2,000 verdicts of a noisy judge, starting at the SFT policy, no baseline.
rng = np.random.default_rng(0)
theta = np.log(pi_sft)
for step in range(2000):
    pi = softmax(theta)
    a = rng.choice(3, p=pi)                # sample an answer
    r = float(rng.random() < mu_noisy[a])  # pass or fail
    theta = reinforce_step(theta, a, r, eta=0.1)
print("policy after 2,000 steps:", softmax(theta), "  (page: [0.987 0.009 0.004])")

#%% md
## 2. Rejection sampling as REINFORCE, on the real model

For a language model the "answer" is a whole response $\mathbf a$, and $\log\pi_\theta(\mathbf a\mid s_0)=\sum_t\log\pi_\theta(a_t\mid s_t)$. Given a group of $N$ responses to one prompt with summed log-probabilities `logp_seq` (shape `(N,)`) and rewards `R`:

- **REINFORCE** with baseline $b$: `loss = -mean((R - b) * logp_seq)`; its gradient is the estimate $\frac1N\sum_i(R_i-b)\nabla\log\pi_\theta(\mathbf a_i\mid s_0)$ (with a minus sign, because we minimize).
- **Rejection sampling** = SFT on the kept responses: the mean of $-\log\pi_\theta$ over the responses with $R=1$.

### Exercise 4: `reinforce_loss` and `filtered_sft_loss`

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
Now the check on Qwen2.5-0.5B. We take one GSM8K problem from the `rejection_sampling` notebook where between 2 and 6 of the 8 samples passed, compute the gradient of both losses with respect to the last transformer block, and compare. [The page](https://machinelearningcoban.com/posttrainingllm/policy-gradient#eq:filtered-sft) says they point the same way, and the REINFORCE gradient is $K/N$ times the SFT one ($K$ responses kept out of $N$).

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
Subtracting the mean reward as a baseline changes the direction: the failed samples now get a negative weight and are pushed down, which rejection sampling never does. The next section explains why this is allowed.

#%% md
## 3. Baselines

Subtracting a constant $b$ from the reward leaves the expected update unchanged (the score averages to zero) but changes how much single estimates scatter. With $R=(1,0,0)$ and $\pi=(0.5,0.3,0.2)$, each sampled answer $a$ gives one gradient estimate $g_a=(R_a-b)(e_a-\pi)$. The **total variance** is the sum over the $K$ components of their variance under $a\sim\pi$:

$$\mathrm{TotVar}=\sum_a\pi(a)\,\big\|g_a-\bar g\big\|^2,\qquad \bar g=\sum_a\pi(a)\,g_a.$$

### Exercise 5: `gradient_estimates` and `total_variance`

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
### Exercise 6: `optimal_baseline`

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
**Lock-in without a baseline.** Over a whole run the difference is larger than the variance suggests. This is [the page's experiment](https://machinelearningcoban.com/posttrainingllm/baselines#reinforce-with-a-baseline): the noisy example with every reward shifted by $+10$, so the rewards are $10$ or $11$. We run 2,000 independent runs of 1,000 steps with $\eta=0.1$, with $b=0$ or with $b$ the running mean reward. The code is vectorized (one row per run) and does the same update as your `reinforce_step`.

#%%
def run_lockin(shift, use_baseline, runs=2000, steps=1000, eta=0.1, seed=0):
    """Returns pi(A) after every step, shape (steps, runs), and the final policies, shape (runs, 3)."""
    rng = np.random.default_rng(seed)
    theta, avg = np.tile(np.log(pi_sft), (runs, 1)), np.zeros(runs)
    p_A = np.zeros((steps, runs))
    pi = np.tile(pi_sft, (runs, 1))
    for t in range(steps):
        a = (pi.cumsum(1) > rng.random((runs, 1))).argmax(1)
        r = shift + (rng.random(runs) < mu_noisy[a])
        b = avg if use_baseline else 0.0
        theta += eta * (r - b)[:, None] * (np.eye(3)[a] - pi)
        avg += (r - avg) / (t + 1)             # r enters the average only after the step
        pi = np.exp(theta - theta.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
        p_A[t] = pi[:, 0]
    return p_A, pi

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, use_b in zip(axes, [False, True]):
    p_A, pi_end = run_lockin(10, use_b)
    name = "running-mean baseline" if use_b else "no baseline"
    print(f"rewards shifted by +10, {name:21s}: {(pi_end.argmax(1) != 0).mean():4.0%} of the runs end on a wrong answer")
    ax.plot(p_A[:, :30], c="C0", alpha=0.4, lw=0.8); ax.set_title(name); ax.set_xlabel("step")
axes[0].set_ylabel("pi(A), 30 runs"); plt.tight_layout(); plt.show()

#%% md
Without a baseline, every sample pushes up whichever answer was drawn, so a few early samples can make a wrong answer dominate. Try `run_lockin(0, False)`: without the shift, no run ends on a wrong answer.

#%% md
## 4. Exploration

The policy gradient learns only from the answers it samples. If the model gives the correct answer probability $p$, a batch of $N$ samples contains no correct answer with probability $(1-p)^N$. In such a batch every reward is $0$, and nothing is learned.

The *entropy* $H(\pi)=-\sum_a\pi(a)\ln\pi(a)$ measures how spread out the policy still is. Near zero, it almost always gives the same answer, and it has stopped exploring.

### Exercise 7: `miss_probability` and `entropy`

Use the natural logarithm, so the entropy is in nats. You can assume that every probability is positive.

#%%
def miss_probability(p, N):
    """p: probability of a correct answer, N: batch size. Returns the chance that no sample in the batch is correct."""
    ### START CODE HERE ### (≈ 1 line)
    miss = (1 - p) ** N  #>> miss = None
    ### END CODE HERE ###
    return miss


def entropy(pi):
    """pi: (K,) probabilities, all positive. Returns the entropy in nats (float)."""
    ### START CODE HERE ### (≈ 1 line)
    H = float(-(pi * np.log(pi)).sum())  #>> H = None
    ### END CODE HERE ###
    return H

#%%
tests.test_exploration_by_sampling(miss_probability, entropy)

# The page's example: A is just as correct, but the model writes it 1% of the time.
pi_rare = np.array([0.01, 0.59, 0.40])
print(f"push on A's logit: {exact_gradient(pi_sft, R_key)[0]:.4f} at the SFT policy, "
      f"{exact_gradient(pi_rare, R_key)[0]:.4f} when A is rare")
for N in [8, 64, 512]:
    print(f"batch of {N:3d}: no A with probability {miss_probability(0.01, N):.3f}")

#%% md
Now follow the entropy during the REINFORCE run of Exercise 3. The page reports a fall from $1.03$ to $0.08$ nats.

#%%
rng = np.random.default_rng(0)
theta = np.log(pi_sft)
H = [entropy(pi_sft)]
for step in range(2000):
    pi = softmax(theta)
    a = rng.choice(3, p=pi)
    r = float(rng.random() < mu_noisy[a])
    theta = reinforce_step(theta, a, r, eta=0.1)
    H.append(entropy(softmax(theta)))
print(f"entropy: {H[0]:.2f} nats at the SFT policy, {H[-1]:.2f} after 2,000 steps")
plt.figure(figsize=(5, 3.2))
plt.plot(H); plt.xlabel("step"); plt.ylabel("entropy (nats)"); plt.tight_layout(); plt.show()

#%% md
## 5. Many prompts

With many prompts, each prompt $s_0$ gets its own baseline $b(s_0)$. We estimate it with the mean reward of the $N$ responses sampled for that prompt.

### Exercise 8: `prompt_weights`

#%%
def prompt_weights(R):
    """R: (B, N) rewards of N responses to each of B prompts. Returns the (B, N) weights R - b(s_0)."""
    ### START CODE HERE ### (≈ 1 line)
    w = R - R.mean(axis=1, keepdims=True)  #>> w = None
    ### END CODE HERE ###
    return w

#%%
tests.test_prompt_weights(prompt_weights)

# The page's table: the model passes the easy prompt 90% of the time and the hard one 10%.
R = np.array([[1.0] * 9 + [0.0], [1.0] + [0.0] * 9])
w = prompt_weights(R)
print("                        global b = 0.5   per-prompt b")
for name, i, j in [("pass on easy prompt", 0, 0), ("fail on easy prompt", 0, 9),
                   ("pass on hard prompt", 1, 0), ("fail on hard prompt", 1, 9)]:
    print(f"{name:23s} {R[i, j] - 0.5:+14.1f} {w[i, j]:+14.1f}")

#%% md
The mean $b(s_0)$ includes the reward it is subtracted from. [The page](https://machinelearningcoban.com/posttrainingllm/many-prompts#reinforce-over-many-prompts) says that this shrinks the average step by a factor $1-1/N$ and leaves its direction unchanged. Check it on the running example with the answer key, by averaging over many groups of $N$ samples:

#%%
rng = np.random.default_rng(0)
g_exact = exact_gradient(pi_sft, R_key)
print("exact gradient:", g_exact)
for N in [2, 4, 8]:
    a = rng.choice(3, p=pi_sft, size=(200_000, N))               # one row per group
    w = prompt_weights(R_key[a])
    g = (w[:, :, None] * (np.eye(3)[a] - pi_sft)).mean((0, 1))   # average over groups and samples
    print(f"N = {N}: average step {g}, first component / exact = {g[0] / g_exact[0]:.3f}   (1 - 1/N = {1 - 1/N:.3f})")

#%% md
GRPO, discussed in a later chapter, builds on this idea of one group of samples per prompt.

#%% md
## 6. Optional: evaluating one policy with another's samples

REINFORCE needs samples from the current policy. Suppose we have only logged samples from an older one, the *behavior policy* $\pi_b$. The value of a new policy $\pi$ can still be estimated, by weighting each logged reward by how much more likely the new policy is to choose that action. This is **inverse propensity scoring** (IPS), and the ratios are called *importance weights*, a tool discussed in a later chapter:

$$\hat J_{\text{IPS}}(\pi)=\frac1n\sum_{i=1}^n\frac{\pi(a_i\mid s_i)}{\pi_b(a_i\mid s_i)}\,r_i.$$

### Exercise 9: `ips_estimate`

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

# One state, two actions: pi_b = (0.8, 0.2), new policy (0.2, 0.8), success rates (0.3, 0.5): true value 0.46.
rng = np.random.default_rng(0)
pi_b, pi_new, mu2 = np.array([[0.8, 0.2]]), np.array([[0.2, 0.8]]), np.array([0.3, 0.5])
ests = []
for _ in range(2000):
    a = (rng.random(200) < pi_b[0, 1]).astype(int)
    r = (rng.random(200) < mu2[a]).astype(float)
    ests.append(ips_estimate(pi_new, pi_b, np.zeros(200, int), a, r))
print(f"IPS from 200 logged rounds: mean {np.mean(ests):.3f} (true 0.46), std {np.std(ests):.3f}")
print(f"naive average of the logged rewards: {0.8 * 0.3 + 0.2 * 0.5:.2f} (the behavior policy's own value)")
