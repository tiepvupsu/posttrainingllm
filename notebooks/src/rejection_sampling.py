#%% md
# Practice: Rejection sampling and expert iteration

Companion to [Sampling responses for training](https://machinelearningcoban.com/posttrainingllm/training-samples) and [Rejection sampling and expert iteration](https://machinelearningcoban.com/posttrainingllm/rejection-sampling).

SFT copies its demonstrations. Rejection sampling needs no demonstrations, only a **checker**: the model attempts each problem $N$ times, the checker keeps the attempts that pass, and the model is fine-tuned on them. Starting from the SFT model saved by `sft`, you will run one round of this loop on GSM8K.

| # | You implement | Page |
|:--|:--|:--|
| 1 | `apply_temperature`: the sampling distribution at temperature $\kappa$ (and greedy as $\kappa\to0$) | [Decoding settings](https://machinelearningcoban.com/posttrainingllm/sampling#decoding-settings-change-the-distribution) |
| 2 | `pass_at_k`: the chance that at least one of $k$ samples passes, estimated from $n$ samples | [In practice](https://machinelearningcoban.com/posttrainingllm/rejection-sampling#in-practice), [pass@N](https://machinelearningcoban.com/posttrainingllm/best-of-n#how-much-it-helps-passn) |
| 3 | `keep_passing`: the *Keep* step: passing, distinct samples, at most a few per prompt | [The loop](https://machinelearningcoban.com/posttrainingllm/rejection-sampling#the-loop) |

The *Sample*, *Check* and *Fine-tune* steps are written for you (fine-tuning reuses the SFT loss of the `sft` notebook).

**Runtime** on an M1 Max (plugged in): about 13 minutes (two rounds of sampling 1,600 responses, two fine-tuning passes, one evaluation). Peak memory about 9 GB. Part 2's samples are saved for `policy_gradient`.

#%%
import os, sys, math, time, json, random
from collections import Counter
sys.path[:0] = [os.path.abspath(p) for p in (".", "..")]   # the folder with common, utils and tests
import numpy as np
import torch
import matplotlib.pyplot as plt
from utils import *
import tests

set_seed(0)
train, test = load_gsm8k()
tok = load_tokenizer()
model = load_model(sft_checkpoint())

#%% md
## 1. Sampling for training: temperature 1

Training samples must come from $\pi_\theta$ itself, so they are drawn at temperature $\kappa=1$ with no top-$k$ or top-$p$. At temperature $\kappa$ the next token is drawn from $\mathrm{softmax}(z/\kappa)$; as $\kappa\to0$ this puts all the probability on the largest logit (greedy decoding).

### Exercise 1: `apply_temperature`

Return the probabilities $\mathrm{softmax}(z/\kappa)$ for a `(..., V)` tensor of logits. For `kappa == 0` return the greedy distribution: a one-hot vector on the `argmax` (use `F.one_hot(z.argmax(-1), V).float()` or build it yourself).

#%%
import torch.nn.functional as F

def apply_temperature(logits, kappa):
    """logits: (..., V) tensor; kappa >= 0. Returns probabilities of the same shape."""
    ### START CODE HERE ### (≈ 3 lines)
    if kappa == 0:  #>> if kappa == 0:
        probs = F.one_hot(logits.argmax(-1), logits.shape[-1]).float()  #>> probs = None
    else:  #>> else:
        probs = (logits / kappa).softmax(-1)  #>> probs = None
    ### END CODE HERE ###
    return probs

#%%
tests.test_apply_temperature(apply_temperature)
z = torch.tensor([2.0, 1.0, 0.0])
for kappa in [0, 0.5, 1.0, 2.0]:
    print(f"kappa = {kappa}: {apply_temperature(z, kappa).numpy().round(3)}")

#%% md
Why temperature 1 and not greedy: with greedy decoding every attempt is the same, so there is nothing to compare and nothing new to keep. Eight attempts at one problem, both ways:

#%%
q = train[RS_IDX[3]]
prompt = format_prompt(q["question"])
for kappa in [0.0, 1.0]:
    comps = generate(model, tok, [prompt] * 8, temperature=kappa, max_new_tokens=256)
    answers = [extract_answer(c) for c in comps]
    print(f"temperature {kappa}: {len(set(map(truncate, comps)))} distinct responses out of 8; final answers {answers}"
          f"; reference {q['answer']}")

#%% md
## 2. Sample and check

The *Sample* and *Check* steps: $N=8$ responses at temperature 1 for each of 200 practice problems, each scored by the answer key $R\in\{0,1\}$ (`answer_key` in `common.py`: the response must end in `#### <number>` with the right number).

#%%
N, N_PROBLEMS = 8, 200
problems = [train[i] for i in RS_IDX[:N_PROBLEMS]]

def sample_and_check(model, problems):
    comps = generate(model, tok, [format_prompt(p["question"]) for p in problems], temperature=1.0,
                     num_return_sequences=N, batch_size=128, max_new_tokens=256)
    out = []
    for k, p in enumerate(problems):
        cs = [truncate(c) for c in comps[k * N:(k + 1) * N]]
        out.append({"question": p["question"], "answer": p["answer"], "completions": cs,
                    "rewards": [answer_key(c, p["answer"]) for c in cs]})
    free_memory()
    return out

with Timer(f"sampling {N_PROBLEMS * N} responses"):
    samples = sample_and_check(model, problems)
json.dump(samples, open(os.path.join(PRACTICE_DATA, "rs_samples.json"), "w"))
s = samples[0]
for c, r in zip(s["completions"][:2], s["rewards"][:2]):
    print(f"--- R = {r}\n{c}")

#%% md
### Exercise 2: `pass_at_k`

The pass rate of a prompt is $p$; with $k$ independent samples, at least one passes with probability $1-(1-p)^k$. We do not know $p$, only that $c$ of our $n$ samples passed. The unbiased estimate (Chen et al., 2021) counts, among all ways to choose $k$ of the $n$ samples, the fraction that contain at least one pass:

$$\text{pass@}k=1-\binom{n-c}{k}\Big/\binom{n}{k}.$$

If $n-c<k$, every choice contains a pass, so the value is 1. Use `math.comb`.

#%%
def pass_at_k(n, c, k):
    """n samples of which c passed; returns the estimated probability that at least one of k samples passes."""
    ### START CODE HERE ### (≈ 3 lines)
    if n - c < k:  #>> if None:
        return 1.0  #>> return None
    value = 1.0 - math.comb(n - c, k) / math.comb(n, k)  #>> value = None
    ### END CODE HERE ###
    return value

#%%
tests.test_pass_at_k(pass_at_k)

#%%
def pass_rates(samples):
    return np.array([sum(s["rewards"]) / N for s in samples])

p = pass_rates(samples)
counts = Counter(int(round(x * N)) for x in p)
ks = list(range(1, N + 1))
pak = [np.mean([pass_at_k(N, sum(s["rewards"]), k) for s in samples]) for k in ks]
print(f"mean pass rate: {p.mean():.1%}; problems with 0/{N} passing: {counts[0] / len(p):.0%}, "
      f"with {N}/{N}: {counts[N] / len(p):.0%}; pass@1 = {pak[0]:.0%}, pass@{N} = {pak[-1]:.0%}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(range(N + 1), [counts[k] for k in range(N + 1)])
ax[0].set_xlabel(f"passing samples out of {N}"); ax[0].set_ylabel("problems"); ax[0].set_title("Per-problem pass rate")
ax[1].plot(ks, [100 * x for x in pak], "o-")
ax[1].set_xlabel("k"); ax[1].set_ylabel("pass@k (%)"); ax[1].set_ylim(0, 100)
ax[1].set_title("At least one of k samples passes")
plt.tight_layout(); plt.show()

#%% md
The gap between pass@1 and pass@8 is what rejection sampling can harvest: on many problems the model *sometimes* gets it right, and those successes become training data. Problems with 0/8 contribute nothing ([What rejection sampling still lacks](https://machinelearningcoban.com/posttrainingllm/rs-policy-gradient#what-rejection-sampling-still-lacks) returns to this).

## 3. Keep

### Exercise 3: `keep_passing`

`samples` is a list of dicts with keys `question`, `completions` (list of $N$ strings) and `rewards` (list of $N$ values in $\{0,1\}$). Return a flat list of `(question, completion)` pairs with, for each problem:

- only completions with reward 1;
- duplicates removed (keep the first occurrence; order otherwise unchanged);
- at most `max_per_prompt` of them, so that easy problems do not flood the training set.

#%%
def keep_passing(samples, max_per_prompt=4):
    """Returns a list of (question, completion) pairs: passing, distinct, at most max_per_prompt per problem."""
    kept = []
    for s in samples:
        ### START CODE HERE ### (≈ 3 lines)
        good = [c for c, r in zip(s["completions"], s["rewards"]) if r == 1]  #>> good = None      # passing completions
        good = list(dict.fromkeys(good))  #>> good = None      # remove duplicates, keep order
        kept += [(s["question"], c) for c in good[:max_per_prompt]]  #>> kept += None
        ### END CODE HERE ###
    return kept

#%%
tests.test_keep_passing(keep_passing)
kept = keep_passing(samples)
print(f"kept {len(kept)} samples from {sum(any(s['rewards']) for s in samples)} of {len(samples)} problems")

#%% md
## 4. Fine-tune on the kept samples, and measure

The *Fine-tune* step is ordinary SFT on the kept samples: two passes, batches of 8. Then we sample the same 200 practice problems again to see whether the pass rate rose, and evaluate greedy accuracy on 100 test problems.

#%%
def finetune(model, pairs, epochs=1, batch=8, micro=4, lr=1e-5, warmup=5):
    examples = [build_example(tok, q, c) for q, c in pairs]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    n_steps = epochs * math.ceil(len(examples) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (n_steps - s) / (n_steps - warmup))))
    losses = []
    for epoch in range(epochs):
        order = random.Random(epoch).sample(range(len(examples)), len(examples))
        for i in range(0, len(order), batch):
            model.train()
            b, total = order[i:i + batch], 0.0
            for k in range(0, len(b), micro):
                ids, labels, attn = collate(tok, [examples[j] for j in b[k:k + micro]])
                loss = sft_loss_lean(model, ids, labels, attn) * len(b[k:k + micro]) / len(b)
                loss.backward(); total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); losses.append(total)
            free_memory()
    memory("end of fine-tuning")
    del opt; free_memory()
    return losses

sft_results = json.load(open(os.path.join(sft_checkpoint(), "results.json")))
with Timer("fine-tuning"):
    losses = finetune(model, kept, epochs=2, lr=2e-5)
with Timer("sampling again"):
    after = sample_and_check(model, problems)
with Timer("test evaluation"):
    acc, _ = evaluate(model, tok, test, n=100)
print(f"practice problems, pass rate (T=1): {pass_rates(samples).mean():.1%} -> {pass_rates(after).mean():.1%}")
print(f"test accuracy (greedy, 100 problems): {sft_results['sft_acc']:.0%} (SFT) -> {acc:.0%} (after one round)")

#%%
before_c, after_c = Counter(int(round(x * N)) for x in pass_rates(samples)), Counter(int(round(x * N)) for x in pass_rates(after))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(losses); ax[0].set_xlabel("step"); ax[0].set_ylabel("SFT loss"); ax[0].set_title("Fine-tuning on kept samples")
w = 0.4
ax[1].bar([k - w / 2 for k in range(N + 1)], [before_c[k] for k in range(N + 1)], w, label="SFT model")
ax[1].bar([k + w / 2 for k in range(N + 1)], [after_c[k] for k in range(N + 1)], w, label="after one round")
ax[1].set_xlabel(f"passing samples out of {N}"); ax[1].set_ylabel("problems"); ax[1].legend()
ax[1].set_title("The pass-rate histogram moves right")
plt.tight_layout(); plt.show()
memory("end")

#%% md
**What to look for.** The pass rate on the practice problems goes up: the model is trained on its own successes and now produces them more often. Test accuracy does not follow (in our run it went from 30% to 24%, within the noise of 100 test problems, about ±5 points): 257 samples from 110 problems teach those problems, not GSM8K in general. Problems with 0/8 stay stuck: no sample passed, so there was nothing to keep. That, and the failures thrown away, are the limits that the policy gradient (the `policy_gradient` notebook) makes precise.
