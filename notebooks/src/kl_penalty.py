#%% md
# Practice: Staying close to the starting model

Companion to the chapter *Staying Close to the Starting Model*: [the KL-regularized objective](https://machinelearningcoban.com/posttrainingllm/kl-objective), [forward versus reverse KL](https://machinelearningcoban.com/posttrainingllm/forward-reverse-kl), [where the objective ends up](https://machinelearningcoban.com/posttrainingllm/kl-optimum), [estimating the KL from samples](https://machinelearningcoban.com/posttrainingllm/kl-estimators) and [the basic RL loop](https://machinelearningcoban.com/posttrainingllm/basic-loop).

$$\max_\theta\ \mathbb E_{s_0}\Big[\mathbb E_{\mathbf a\sim\pi_\theta(\cdot\mid s_0)}[R(s_0,\mathbf a)]-\beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid s_0)\,\Vert\,\pi_{\text{ref}}(\cdot\mid s_0)\big)\Big]$$

Sections 1 to 4 use the running example (three answers A, B, C to the discount prompt, $\pi_{\text{ref}}=(0.5,0.3,0.2)$, answer key $R=(1,0,0)$). Section 5 measures the KL between two real models, token by token: the SFT model saved by the `sft` notebook against the base model it started from.

| # | You implement | Page |
|:--|:--|:--|
| 1 | `forward_reverse_kl`: both directions of the KL | [Forward versus reverse KL](https://machinelearningcoban.com/posttrainingllm/forward-reverse-kl) |
| 2 | `kl_optimum`: $\pi^\star\propto\pi_{\text{ref}}\,e^{R/\beta}$ | [Where the objective ends up](https://machinelearningcoban.com/posttrainingllm/kl-optimum) |
| 3 | `kl_estimators`: per-token $k_1$ and $k_3$ from log-probabilities | [Estimating the KL](https://machinelearningcoban.com/posttrainingllm/kl-estimators) |
| 4 | `basic_loop_update`: steps 3 to 5 of the basic RL loop (shaped reward, baseline, update) | [The basic RL loop](https://machinelearningcoban.com/posttrainingllm/basic-loop) |
| 5 | `kl_grad_via_reward`: the gradient of the KL as $\mathbb E[\psi\,k_1]$ | [Why the KL goes in the reward](https://machinelearningcoban.com/posttrainingllm/basic-loop#kl-in-reward) |

**Runtime:** about 1 minute on an M1 Max; Section 5 loads two copies of Qwen2.5-0.5B (peak memory about 8 GB).

#%%
import os, sys, math
sys.path[:0] = [os.path.abspath(p) for p in (".", "..")]   # the folder with common, utils and tests
import numpy as np
import torch
import matplotlib.pyplot as plt
import tests

np.set_printoptions(precision=3, suppress=True)
pi_ref = np.array([0.5, 0.3, 0.2])
R_key = np.array([1.0, 0.0, 0.0])

def softmax(theta):
    e = np.exp(theta - theta.max())
    return e / e.sum()

#%% md
## 1. Forward versus reverse KL

For a target $p$ and a model $q$: forward $\mathrm{KL}(p\Vert q)=\sum_a p(a)\log\frac{p(a)}{q(a)}$ averages under the target (mass-covering, used by SFT); reverse $\mathrm{KL}(q\Vert p)$ averages under the model (mode-seeking, used by the RL objective above).

### Exercise 1: `forward_reverse_kl`

#%%
def forward_reverse_kl(p, q):
    """p: target, q: model, both (K,) with positive entries. Returns (KL(p||q), KL(q||p)) as floats."""
    ### START CODE HERE ### (≈ 2 lines)
    fwd = float((p * np.log(p / q)).sum())  #>> fwd = None
    rev = float((q * np.log(q / p)).sum())  #>> rev = None
    ### END CODE HERE ###
    return fwd, rev

#%%
tests.test_forward_reverse_kl(forward_reverse_kl)
p = np.array([0.495, 0.01, 0.495])
for name, q in [("q1, commits", np.array([0.98, 0.01, 0.01])), ("q2, spreads", np.array([0.34, 0.32, 0.34]))]:
    f, r = forward_reverse_kl(p, q)
    print(f"{name}: forward {f:.2f}, reverse {r:.2f}")

#%% md
## 2. Where the objective ends up

For each prompt the maximizer of $\mathbb E_\pi[R]-\beta\,\mathrm{KL}(\pi\Vert\pi_{\text{ref}})$ is

$$\pi^\star(\mathbf a)=\frac{1}{Z}\,\pi_{\text{ref}}(\mathbf a)\,e^{R(\mathbf a)/\beta},\qquad Z=\sum_{\mathbf a}\pi_{\text{ref}}(\mathbf a)\,e^{R(\mathbf a)/\beta}.$$

### Exercise 2: `kl_optimum`

#%%
def kl_optimum(pi_ref, R, beta):
    """Returns the (K,) optimal KL-regularized policy for reference pi_ref, rewards R and coefficient beta > 0."""
    ### START CODE HERE ### (≈ 2 lines)
    w = pi_ref * np.exp(R / beta)  #>> w = None   # reweight the reference
    pi_star = w / w.sum()  #>> pi_star = None   # divide by Z
    ### END CODE HERE ###
    return pi_star

#%%
tests.test_kl_optimum(kl_optimum)

def objective(pi, beta):
    return pi @ R_key - beta * (pi * np.log(pi / pi_ref)).sum()

print(f"{'beta':>6s}   pi* = (A, B, C)          KL(pi*||pi_ref)")
for beta in [1.0, 0.5, 1 / 3]:
    ps = kl_optimum(pi_ref, R_key, beta)
    print(f"{beta:6.3f}   {ps}   {(ps * np.log(ps / pi_ref)).sum():.2f}")

# Sanity check: no random policy beats pi* on the objective.
rng = np.random.default_rng(0)
ps = kl_optimum(pi_ref, R_key, 1.0)
others = rng.dirichlet(np.ones(3), 10_000)
print(f"objective at pi*: {objective(ps, 1.0):.4f}; best of 10,000 random policies: "
      f"{max(objective(q, 1.0) for q in others):.4f}")

#%% md
## 3. Estimating the KL from samples

For a sampled token $a_t\sim\pi_\theta(\cdot\mid s_t)$, with $\rho_t=\pi_{\text{ref}}(a_t\mid s_t)/\pi_\theta(a_t\mid s_t)$:

$$k_1=-\log\rho_t=\log\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{ref}}(a_t\mid s_t)},\qquad k_3=\rho_t-1-\log\rho_t.$$

Both average to the KL; $k_3$ is never negative and is much less noisy when the two models are close.

### Exercise 3: `kl_estimators`

The inputs are **log**-probabilities (that is what a model gives you): tensors of any shape, element by element. Compute $\log\rho_t$ first, then $\rho_t=e^{\log\rho_t}$.

#%%
def kl_estimators(logp, logp_ref):
    """logp = log pi_theta(a_t|s_t), logp_ref = log pi_ref(a_t|s_t), same shape. Returns (k1, k3), same shape."""
    ### START CODE HERE ### (≈ 3 lines)
    log_rho = logp_ref - logp  #>> log_rho = None
    k1 = -log_rho  #>> k1 = None
    k3 = torch.exp(log_rho) - 1 - log_rho  #>> k3 = None
    ### END CODE HERE ###
    return k1, k3

#%%
tests.test_kl_estimators(kl_estimators)
pi = torch.tensor([0.8, 0.1, 0.1]); ref = torch.tensor(pi_ref, dtype=torch.float32)
k1, k3 = kl_estimators(pi.log(), ref.log())
for name, k in [("k1", k1), ("k3", k3)]:
    m = (pi * k).sum()
    print(f"{name}: values {k.numpy().round(3)}, mean {m:.3f}, variance {(pi * (k - m) ** 2).sum():.2f}")
print(f"true KL(pi || pi_ref) = {(pi * (pi / ref).log()).sum():.3f}")

#%% md
## 4. The basic RL loop

One iteration, for a batch of sampled answers $a_1,\dots,a_B$ (step 2, *Generate*, is done for you):

3. **Score**: the KL-shaped reward $\tilde R_i=R(a_i)-\beta\,k_1(a_i)$, with $k_1(a)=\log\frac{\pi_\theta(a)}{\pi_{\text{ref}}(a)}$, treated as a fixed number.
4. **Baseline**: $\hat A_i=\tilde R_i-\frac1B\sum_j\tilde R_j$.
5. **Update**: $\theta\leftarrow\theta+\eta\,\frac1B\sum_i\hat A_i\,(e_{a_i}-\pi_\theta)$.

### Exercise 4: `basic_loop_update`

`a` is an integer array of the $B$ sampled answers. You may use `softmax` (defined above) and `np.eye(K)[a]` for the one-hot rows.

#%%
def basic_loop_update(theta, pi_ref, R, beta, eta, a):
    """theta: (K,) logits of pi_theta; a: (B,) sampled answers. Returns the new theta after steps 3-5."""
    pi = softmax(theta)
    ### START CODE HERE ### (≈ 5 lines)
    k1 = np.log(pi[a] / pi_ref[a])  #>> k1 = None            # (B,) KL estimate of each sample
    shaped = R[a] - beta * k1  #>> shaped = None        # (B,) step 3
    adv = shaped - shaped.mean()  #>> adv = None           # (B,) step 4
    score = np.eye(len(pi))[a] - pi  #>> score = None         # (B, K): e_{a_i} - pi
    new_theta = theta + eta * (adv[:, None] * score).mean(0)  #>> new_theta = None     # step 5
    ### END CODE HERE ###
    return new_theta

#%%
tests.test_basic_loop_update(basic_loop_update)

# The page's one-step example: samples A, B, A, C, eta = 1.
theta = basic_loop_update(np.log(pi_ref), pi_ref, R_key, 1 / 3, 1.0, np.array([0, 1, 0, 2]))
print("after one step on A, B, A, C:", softmax(theta), "  (page: [0.593 0.244 0.163])")

# The full loop, as on the page: beta = 1/3, eta = 0.1, B = 64, 3,000 steps.
rng = np.random.default_rng(0)
beta, eta, B = 1 / 3, 0.1, 64
theta, hist = np.log(pi_ref), []
for step in range(3000):
    a = rng.choice(3, size=B, p=softmax(theta))          # 2. generate
    theta = basic_loop_update(theta, pi_ref, R_key, beta, eta, a)
    hist.append(softmax(theta))
hist = np.array(hist)
print("after 3,000 steps:", hist[-1], "  closed form pi* =", kl_optimum(pi_ref, R_key, beta))
plt.figure(figsize=(5, 3.2))
for k, name in enumerate("ABC"):
    plt.plot(hist[:, k], label=f"pi({name})")
    plt.axhline(kl_optimum(pi_ref, R_key, beta)[k], ls=":", c="k", lw=0.8)
plt.xscale("log"); plt.xlabel("step"); plt.ylabel("probability"); plt.legend(); plt.title("The loop reaches pi* (dotted)")
plt.tight_layout(); plt.show()

#%% md
### Exercise 5: why the KL goes in the reward

The update needs $\nabla_\theta\mathrm{KL}(\pi_\theta\Vert\pi_{\text{ref}})$. With $\psi(a)=\nabla_\theta\log\pi_\theta(a)=e_a-\pi_\theta$, the page derives $\nabla\mathrm{KL}=\mathbb E_{a\sim\pi_\theta}[\psi(a)\,k_1(a)]$: exactly what the loop computes when $-\beta k_1$ sits in the reward. Implement the right-hand side as an exact average over the $K$ answers; the test compares it with a finite-difference gradient of the KL.

Also compute $\mathbb E[\nabla_\theta k_1]$, which is what you would get by putting $k_1$ in the **loss** and differentiating it: since $\nabla k_1(a)=\psi(a)$, it is $\mathbb E[\psi(a)]$.

#%%
def kl_grad_via_reward(theta, pi_ref):
    """Returns (E[psi k1], E[grad k1]) as two (K,) arrays, exact averages under pi_theta = softmax(theta)."""
    pi = softmax(theta)
    ### START CODE HERE ### (≈ 4 lines)
    psi = np.eye(len(pi)) - pi  #>> psi = None                     # (K, K): row a is psi(a)
    k1 = np.log(pi / pi_ref)  #>> k1 = None                      # (K,): k1(a)
    via_reward = pi @ (psi * k1[:, None])  #>> via_reward = None              # E[psi(a) k1(a)]
    via_loss = pi @ psi  #>> via_loss = None                # E[psi(a)]
    ### END CODE HERE ###
    return via_reward, via_loss

#%%
tests.test_kl_grad_via_reward(kl_grad_via_reward)
th = np.log([0.8, 0.1, 0.1])
via_reward, via_loss = kl_grad_via_reward(th, pi_ref)
print("k1 in the reward, E[psi k1]:", via_reward, "   k1 in the loss, E[grad k1]:", via_loss, "(no signal)")

#%% md
## 5. The KL between two real models

How far did SFT move the model? Take $\pi_\theta$ = the SFT model and $\pi_{\text{ref}}$ = the base model. Sample responses from $\pi_\theta$ at temperature 1, compute both models' log-probabilities of the sampled tokens with one forward pass each, and apply your `kl_estimators` token by token.

#%%
from utils import *
tok = load_tokenizer()
policy = load_model(sft_checkpoint()).eval()
ref = load_model().eval()                          # the base model
train, _ = load_gsm8k()
questions = [train[i]["question"] for i in RL_IDX[:16]]
with Timer("sampling 64 responses"):
    ro = rollout(policy, tok, questions, G=4, max_new_tokens=200)
with torch.no_grad():                              # 8 responses at a time keeps the logits tensor small
    chunks = [slice(i, i + 8) for i in range(0, len(ro["ids"]), 8)]
    logp = torch.cat([response_logprobs(policy, ro["ids"][c], ro["attn"][c], ro["P"]) for c in chunks])
    logp_ref = torch.cat([response_logprobs(ref, ro["ids"][c], ro["attn"][c], ro["P"]) for c in chunks])
k1, k3 = kl_estimators(logp, logp_ref)
m = ro["mask"].bool()
print(f"{m.sum().item()} sampled tokens")
for name, k in [("k1", k1[m]), ("k3", k3[m])]:
    print(f"per token {name}: mean {k.mean():.3f} nats, std {k.std():.3f}, min {k.min():.2f}, max {k.max():.2f}")
seq_kl = (k1 * ro["mask"]).sum(1)
print(f"per response, sum of k1 (= log pi/pi_ref of the response): mean {seq_kl.mean():.1f} nats, "
      f"std {seq_kl.std():.1f}, min {seq_kl.min():.1f}")
memory("two models loaded")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
bins = np.linspace(-4, 6, 60)
ax[0].hist(k1[m].cpu().numpy(), bins, alpha=0.6, label="k1"); ax[0].hist(k3[m].cpu().numpy(), bins, alpha=0.6, label="k3")
ax[0].set_yscale("log"); ax[0].set_xlabel("per-token estimate (nats)"); ax[0].legend(); ax[0].set_title("k1 can be negative, k3 never")
pos = torch.arange(m.shape[1], device=m.device)[None].expand_as(m)
ax[1].scatter(pos[m].cpu(), k1[m].cpu(), s=2, alpha=0.3)
ax[1].set_xlabel("response position t"); ax[1].set_ylabel("k1"); ax[1].set_title("Where SFT moved the model")
plt.tight_layout(); plt.show()

i = int(k1[m].argmax())
b, t = m.nonzero()[i].tolist()
print(f"largest k1 token: {tok.decode(ro['ids'][b, ro['P'] + t])!r} after "
      f"...{tok.decode(ro['ids'][b, ro['P'] + max(0, t - 12):ro['P'] + t])!r}: "
      f"pi = {logp[b, t].exp():.3f}, pi_ref = {logp_ref[b, t].exp():.4f}")
del policy, ref; free_memory()

#%% md
**What to look for.** Most tokens have $k_1\approx0$: SFT barely changed the model's next-token distribution there. A few tokens, typically the format SFT taught (` ####`, the end of the response), carry most of the KL. Summed over a response, single estimates still vary a lot, which is one reason RL recipes watch the KL averaged over a whole batch.
