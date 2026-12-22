#%% md
# Practice: Verifiable rewards and GRPO

Companion to [Verifiable rewards](https://machinelearningcoban.com/posttrainingllm/rlvr) and [GRPO: a baseline from a group of samples](https://machinelearningcoban.com/posttrainingllm/grpo).

You will write the three pieces that turn the basic RL loop into GRPO, then train Qwen2.5-0.5B (the SFT model saved by the `sft` notebook, with LoRA adapters) on GSM8K with them, on a laptop or a single GPU.

| # | You implement | Page |
|:--|:--|:--|
| 1 | `verify`: the reward, a program that checks the final answer | [What a verifier looks like](https://machinelearningcoban.com/posttrainingllm/rlvr#what-a-verifier-looks-like) |
| 2 | `group_advantages`: mean-only, RLOO and GRPO advantages from a group of $G$ samples | [Three group baselines](https://machinelearningcoban.com/posttrainingllm/grpo#three-group-baselines) |
| 3 | `grpo_loss`: the clipped, ratio-weighted policy-gradient loss with a $\beta k_3$ penalty | [Reusing a batch](https://machinelearningcoban.com/posttrainingllm/grpo#reusing-a-batch-the-ratio-and-the-clip), [Estimating the KL](https://machinelearningcoban.com/posttrainingllm/kl-estimators) |

The training loop (sampling, reference log-probabilities, minibatches, logging, evaluation) is written for you and calls your three functions.

**One GRPO iteration**: for each of $B$ prompts $s_0$ sample a group $\mathbf a_1,\dots,\mathbf a_G\sim\pi_{\theta_{\text{old}}}(\cdot\mid s_0)$, score $R_i$ with the verifier, set $\hat A_i=(R_i-\bar R)/(\hat\sigma+\epsilon)$ for every token of response $i$, then take a few gradient steps on

$$\mathcal L(\theta)=-\frac{1}{\sum_{i}T_i}\sum_{i=1}^{BG}\sum_{t<T_i}\Big[\min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\,\hat A_i\big)-\beta\,k_3(i,t)\Big],\qquad \rho_{i,t}=\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}{\pi_{\theta_{\text{old}}}(a_{i,t}\mid s_{i,t})}.$$

(Averaging over all tokens of the batch is the common choice today, as in DAPO; the original GRPO averages per response first. See [Dividing by the length](https://machinelearningcoban.com/posttrainingllm/grpo-limits#dividing-by-the-length).)

**Runtime** on an M1 Max (plugged in): about 24 minutes, almost all in Part 4 (30 GRPO steps of 64 responses, and two evaluations on 200 test problems). Peak memory about 9 GB. **Keep the laptop on power**: on battery the RL steps can be many times slower.

#%%
import os, sys, re, math, time, json, random
sys.path[:0] = [os.path.abspath(p) for p in (".", "..")]   # the folder with common, utils and tests
import numpy as np
import torch
import matplotlib.pyplot as plt
from utils import *
import tests

set_seed(0)

#%% md
## 1. The verifier

The reward is a program. Our responses are GSM8K solutions that end in `#### <number>`. Write a verifier that returns `1.0` only if

- the response (after `.strip()`) contains **exactly one** `####`, and
- ends with `#### <number>`, where the number may have a minus sign, thousands commas, a decimal part, and one trailing period (`#### 1,200`, `#### -3`, `#### 7.50`, `#### 25.`), and
- that number equals the reference `answer` (a string such as `"1200"`) numerically.

Otherwise it returns `0.0`. The "exactly one" rule closes [the loophole from the page](https://machinelearningcoban.com/posttrainingllm/rlvr#what-a-verifier-looks-like): a response that lists several guesses (`#### 24` ... `#### 25`) must not be rewarded.

Hint: `re.fullmatch(r"(?s).*####\s*(-?[\d,]*\.?\d+)\.?", text)` matches the required ending and captures the number; remove commas before `float(...)`.

### Exercise 1: `verify`

#%%
def verify(response, answer):
    """Returns 1.0 if the response ends in '#### <number>' (exactly one '####') and the number equals answer."""
    text = response.strip()
    ### START CODE HERE ### (≈ 5 lines)
    if text.count("####") != 1:  #>> if None:   # not exactly one '####'
        return 0.0  #>> return None
    m = re.fullmatch(r"(?s).*####\s*(-?[\d,]*\.?\d+)\.?", text)  #>> m = None
    if m is None:  #>> if None:   # does not end in '#### <number>'
        return 0.0  #>> return None
    correct = abs(float(m.group(1).replace(",", "")) - float(answer)) < 1e-6  #>> correct = None
    ### END CODE HERE ###
    return float(correct)

#%%
tests.test_verify(verify)

#%% md
## 2. Advantages from a group

For one prompt with rewards $R_1,\dots,R_G$:

- **mean only**: $\hat A_i=R_i-\bar R$;
- **RLOO**: $\hat A_i=R_i-\frac{1}{G-1}\sum_{j\ne i}R_j$;
- **GRPO**: $\hat A_i=(R_i-\bar R)/(\hat\sigma+\epsilon)$, with $\hat\sigma$ the group's standard deviation (divide by $G$, not $G-1$: `unbiased=False`) and $\epsilon=10^{-4}$.

### Exercise 2: `group_advantages`

`R` has shape `(B * G,)`: the $G$ samples of a prompt are consecutive. Reshape it to `(B, G)` with `R.view(-1, G)`, compute along `dim=1` with `keepdim=True`, and return a flat `(B * G,)` tensor.

#%%
def group_advantages(R, G, kind="grpo", eps=1e-4):
    """R: (B*G,) rewards, groups of G consecutive samples. Returns (B*G,) advantages."""
    g = R.view(-1, G)
    ### START CODE HERE ### (≈ 6 lines)
    mean = g.mean(1, keepdim=True)  #>> mean = None
    if kind == "mean":  #>> if kind == "mean":
        A = g - mean  #>> A = None
    elif kind == "rloo":  #>> elif kind == "rloo":
        A = g - (g.sum(1, keepdim=True) - g) / (G - 1)  #>> A = None
    else:  # "grpo"  #>> else:  # "grpo"
        A = (g - mean) / (g.std(1, keepdim=True, unbiased=False) + eps)  #>> A = None
    ### END CODE HERE ###
    return A.reshape(-1)

#%%
tests.test_group_advantages(group_advantages)
R = torch.tensor([1.0, 0, 0, 0])
for kind in ["mean", "rloo", "grpo"]:
    print(f"{kind:5s}: {group_advantages(R, 4, kind).numpy().round(2)}")
print("a group where every sample passes:", group_advantages(torch.ones(4), 4).numpy(), "-> teaches nothing")

#%% md
## 3. The GRPO loss

Inputs are per-token tensors of shape `(N, T)` for $N$ responses padded to length $T$:

- `logp`: $\log\pi_\theta(a_t\mid s_t)$ under the current weights (this one carries the gradient);
- `old_logp`: under $\pi_{\theta_{\text{old}}}$, the weights that generated the batch (fixed);
- `ref_logp`: under the frozen reference $\pi_{\text{ref}}$ (fixed);
- `adv`: shape `(N,)`, one advantage per response, applied to all its tokens;
- `mask`: 1.0 on real response tokens, 0.0 on padding.

Per token: $\rho=e^{\text{logp}-\text{old\_logp}}$; surrogate $=\min(\rho\hat A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\hat A)$; penalty $k_3=e^{\text{ref\_logp}-\text{logp}}-1-(\text{ref\_logp}-\text{logp})$. The loss is $-(\text{surrogate}-\beta k_3)$ averaged over the real tokens of the batch: `(per_token * mask).sum() / mask.sum()`.

### Exercise 3: `grpo_loss`

Use `adv[:, None]` to broadcast over tokens, `torch.clamp`, and `torch.minimum`.

#%%
def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps=0.2, beta=0.04):
    """All per-token tensors are (N, T); adv is (N,). Returns a scalar loss tensor (to minimize)."""
    A = adv[:, None]
    ### START CODE HERE ### (≈ 6 lines)
    ratio = torch.exp(logp - old_logp)  #>> ratio = None
    surr = torch.minimum(ratio * A, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * A)  #>> surr = None
    log_r = ref_logp - logp  #>> log_r = None
    k3 = torch.exp(log_r) - 1 - log_r  #>> k3 = None
    per_token = -(surr - beta * k3)  #>> per_token = None
    loss = (per_token * mask).sum() / mask.sum()  #>> loss = None
    ### END CODE HERE ###
    return loss

#%%
tests.test_grpo_loss(grpo_loss)

#%% md
The clip on the page's group A, B, B, C (old probabilities 0.5, 0.3, 0.2; advantages +1.73, -0.58, -0.58, -0.58): the gradient of each sample's term with respect to its own log-probability, as its probability moves. It stops at $1.2\times0.5=0.6$ for A and at $0.8\times$ old for B and C.

#%%
old = torch.tensor([0.5, 0.3, 0.3, 0.2]).log()
adv = group_advantages(torch.tensor([1.0, 0, 0, 0]), 4)
for factor in [1.0, 1.1, 1.25, 0.9, 0.75]:
    lp = (old + math.log(factor)).clone().requires_grad_()
    grpo_loss(lp[:, None], old[:, None], old[:, None], adv, torch.ones(4, 1), beta=0.0).backward()
    print(f"every probability x {factor:4.2f}: gradient of -loss w.r.t. log pi = {(-lp.grad * 4).numpy().round(2)}")

#%% md
## 4. GRPO on GSM8K

The policy is the SFT model with LoRA adapters (rank 16 on every projection); the reference $\pi_{\text{ref}}$ is the same model with the adapters switched off, so it costs no extra memory. Each step:

1. take 8 training problems, sample a group of $G=8$ responses for each (64 responses, up to 256 tokens, temperature 1);
2. score them with **your** `verify`, and compute **your** `group_advantages`;
3. compute $\log\pi_{\theta_{\text{old}}}$ and $\log\pi_{\text{ref}}$ for every sampled token (no gradient);
4. split the 64 responses into 2 minibatches of 32 and take one optimizer step on each with **your** `grpo_loss` (the second step is slightly off-policy, so the ratio and the clip matter).

#%%
from peft import LoraConfig, get_peft_model

STEPS, PROMPTS, G, MAX_NEW = 30, 8, 8, 256
MINIBATCHES, MICRO, LR, CLIP, BETA = 2, 4, 5e-5, 0.2, 0.04
N_TEST = 200

train, test = load_gsm8k()
tok = load_tokenizer()
policy = get_peft_model(load_model(sft_checkpoint()), LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
policy.print_trainable_parameters()
params = [p for p in policy.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=LR)

def test_accuracy():
    policy.eval()
    comps = generate(policy, tok, [format_prompt(r["question"]) for r in test[:N_TEST]], batch_size=100)
    free_memory()
    return np.mean([verify(truncate(c), r["answer"]) for c, r in zip(comps, test[:N_TEST])])

with Timer("evaluation before GRPO"):
    acc_before = test_accuracy()
print(f"test accuracy before GRPO (greedy, {N_TEST} problems, your verifier): {acc_before:.1%}")

#%%
problems = [train[i] for i in RL_IDX]
log = []
t_start = time.time()
for step in range(1, STEPS + 1):
    t0 = time.time()
    batch = problems[(step - 1) * PROMPTS: step * PROMPTS]
    ro = rollout(policy, tok, [p["question"] for p in batch], G=G, max_new_tokens=MAX_NEW)
    ids, attn, mask, P = ro["ids"], ro["attn"], ro["mask"], ro["P"]
    R = torch.tensor([verify(truncate(t), p["answer"]) for t, p in zip(ro["texts"], [p for p in batch for _ in range(G)])],
                     device=DEVICE)
    adv = group_advantages(R, G)
    N = len(R)

    old_logp, ref_logp, ent = torch.zeros_like(mask), torch.zeros_like(mask), torch.zeros_like(mask)
    policy.eval()
    with torch.no_grad():
        for s in range(0, N, MICRO):
            sl = slice(s, s + MICRO)
            old_logp[sl], ent[sl] = response_logprobs(policy, ids[sl], attn[sl], P, with_entropy=True)
            with policy.disable_adapter():
                ref_logp[sl] = response_logprobs(policy, ids[sl], attn[sl], P)

    policy.train()
    clipped, kl3 = 0.0, 0.0
    perm = torch.randperm(N).tolist()
    for mb in [perm[k::MINIBATCHES] for k in range(MINIBATCHES)]:
        opt.zero_grad()
        n_tok = mask[mb].sum()
        for s in range(0, len(mb), MICRO):
            idx = mb[s:s + MICRO]
            lp = response_logprobs(policy, ids[idx], attn[idx], P)
            loss = grpo_loss(lp, old_logp[idx], ref_logp[idx], adv[idx], mask[idx], CLIP, BETA)
            (loss * mask[idx].sum() / n_tok).backward()          # token-weighted accumulation over micro-batches
            with torch.no_grad():
                r_ = torch.exp(lp - old_logp[idx]); lr_ = ref_logp[idx] - lp
                clipped += (((r_ - 1).abs() > CLIP).float() * mask[idx]).sum().item()
                kl3 += ((torch.exp(lr_) - 1 - lr_) * mask[idx]).sum().item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    if step == 1:
        memory("during the first step")
    free_memory()

    groups = R.view(-1, G)
    rec = dict(step=step, reward=R.mean().item(), all_same=(groups.std(1) == 0).float().mean().item(),
               kl=kl3 / mask.sum().item(), clip_frac=clipped / mask.sum().item(),
               entropy=((ent * mask).sum() / mask.sum()).item(), length=mask.sum(1).mean().item(), secs=time.time() - t0)
    log.append(rec)
    print(f"step {step:2d}  reward {rec['reward']:.2f}  all-same groups {rec['all_same']:.0%}  KL {rec['kl']:.4f}  "
          f"clipped {rec['clip_frac']:.3f}  entropy {rec['entropy']:.2f}  length {rec['length']:.0f}  ({rec['secs']:.0f}s)")
print(f"[GRPO training: {(time.time() - t_start) / 60:.1f} min]")

#%%
with Timer("evaluation after GRPO"):
    acc_after = test_accuracy()
print(f"test accuracy (greedy, {N_TEST} problems): SFT {acc_before:.1%} -> GRPO {acc_after:.1%}")
print(f"mean training reward: steps 1-10 {np.mean([r['reward'] for r in log[:10]]):.2f}, "
      f"steps {STEPS-9}-{STEPS} {np.mean([r['reward'] for r in log[-10:]]):.2f}")
memory("end")

def smooth(x, k=5):
    return np.convolve(x, np.ones(k) / k, "valid")

steps = [r["step"] for r in log]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for a, key, title in zip(ax, ["reward", "all_same", "kl", "entropy"],
                         ["mean reward (training samples)", "groups with all-same rewards", "KL to reference (k3)",
                          "entropy per token"]):
    a.plot(steps, [r[key] for r in log], alpha=0.35)
    a.plot(steps[4:], smooth([r[key] for r in log]), lw=2)
    a.set_title(title); a.set_xlabel("step")
plt.tight_layout(); plt.show()

#%% md
**What to look for.**

- **Reward** on the training samples drifts up (in our run from 0.20 on average over steps 1 to 10 to 0.32 over steps 21 to 30); with 64 responses per step it is noisy (the thick line is a 5-step average). Test accuracy did not move in 30 steps (28.0% before and after): a run this short is within the evaluation's own noise ($\pm3$ points on 200 problems), and the training problems are different problems.
- **All-same groups**: with a pass rate around 30%, a good share of groups are all-fail (or all-pass); their advantages are exactly 0 and they teach nothing, [the main weakness of GRPO](https://machinelearningcoban.com/posttrainingllm/grpo-limits#groups-that-are-all-right-or-all-wrong).
- **Entropy** falls (about 0.9 to 0.5 nats per token): the policy sharpens, which is how it explores less as it learns.
- **KL to the reference** starts at 0 and grows slowly: the $\beta k_3$ penalty and the small learning rate keep the policy near the SFT model.
- **Clipped fraction** stays small: with two minibatches per batch the second step is only slightly off-policy.

Try next: `group_advantages(..., kind="mean")` (no division by $\hat\sigma$), `BETA = 0`, or a larger `LR`, and watch the same four curves.
