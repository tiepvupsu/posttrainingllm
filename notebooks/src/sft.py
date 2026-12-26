#%% md
# Practice: Supervised fine-tuning (SFT)

Companion to [Supervised fine-tuning (SFT)](https://machinelearningcoban.com/posttrainingllm/sft) and the basics it uses: [the next-token model](https://machinelearningcoban.com/posttrainingllm/next-token) and [entropy, cross-entropy and KL](https://machinelearningcoban.com/posttrainingllm/entropy-kl).

You will write the five functions that make SFT work, test each one, and then use them to fine-tune **Qwen2.5-0.5B** (the base model) on 400 human-written **GSM8K** solutions, on a laptop or a single GPU.

| # | You implement | Page |
|:--|:--|:--|
| 1 | `sft_loss_on_distribution`, `kl_divergence`: the SFT loss and the KL on the running example | [What SFT learns](https://machinelearningcoban.com/posttrainingllm/sft#what-sft-learns-the-demonstrator) |
| 2 | `build_example`: a (prompt, response) pair as token ids, with the prompt masked | [The data](https://machinelearningcoban.com/posttrainingllm/sft#the-data-prompts-and-responses), [The loss](https://machinelearningcoban.com/posttrainingllm/sft#the-loss) |
| 3 | `token_logprobs`: $\log\pi_\theta(a_t\mid s_t)$ for every token, from one forward pass | [One forward pass](https://machinelearningcoban.com/posttrainingllm/next-token#estimate-response-log-probability-from-one-forward-pass) |
| 4 | `sft_loss`: the masked loss, averaged per token or per sequence | [The loss](https://machinelearningcoban.com/posttrainingllm/sft#the-loss), [Averaging over tokens](https://machinelearningcoban.com/posttrainingllm/sft#sec:sft-averaging) |
| 5 | `ce_grad_logits`: the gradient of the loss with respect to the logits | [The gradient](https://machinelearningcoban.com/posttrainingllm/sft#the-gradient) |

**How to work.** Write your code only between `### START CODE HERE ###` and `### END CODE HERE ###`; replace each `None`. The comment `(≈ n lines)` says roughly how much code the solution needs. Run the test cell under each exercise: it prints ✅ or tells you what is wrong. Everything else (data, model, training loop, evaluation, plots) is written for you. The worked solution is in `solutions/sft.ipynb`.

**Notation.** The prompt is $s_0$, the response is $\mathbf a=(a_0,\dots,a_{T-1})$, the state before token $t$ is $s_t=(s_0,a_0,\dots,a_{t-1})$, and the model is the policy $\pi_\theta(a_t\mid s_t)$.

**Runtime** on an M1 Max (32 GB, plugged in): about 5 minutes (11 on battery), almost all of it in Part 6 (training and evaluation). Peak memory about 8.5 GB. The fine-tuned model is saved for the other notebooks.

#%%
import os, sys, math, time, json, random
sys.path[:0] = [os.path.abspath(p) for p in (".", "..")]   # the folder with common, utils and tests
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from utils import *
import tests

set_seed(0)
print("device:", DEVICE)

#%% md
## 1. Warm-up: SFT on the running example

Annotators answering the discount prompt ("a shirt costs \$20 after a 20% discount; what was the original price?") wrote answer A (\$25, correct) half the time, B (\$24) 30% of the time and C (\$16) 20%: the demonstrator is $\pi_D=(0.5,0.3,0.2)$.

SFT minimizes the cross-entropy of the model $\pi_\theta$ on data from $\pi_D$, and

$$\mathrm{CE}(\pi_D,\pi_\theta)=-\sum_a\pi_D(a)\log\pi_\theta(a)=H(\pi_D)+\mathrm{KL}(\pi_D\,\Vert\,\pi_\theta),\qquad \mathrm{KL}(p\,\Vert\,q)=\sum_a p(a)\log\frac{p(a)}{q(a)}.$$

### Exercise 1: `sft_loss_on_distribution` and `kl_divergence`

Both take NumPy arrays of probabilities and return a float (natural log, so the unit is nats).

#%%
def sft_loss_on_distribution(pi_D, pi_theta):
    """Expected SFT loss (cross-entropy) of model pi_theta on demonstrations drawn from pi_D.
    pi_D, pi_theta: arrays of shape (K,) that sum to 1. Returns a float."""
    ### START CODE HERE ### (≈ 1 line)
    loss = -(pi_D * np.log(pi_theta)).sum()  #>> loss = None
    ### END CODE HERE ###
    return float(loss)


def kl_divergence(p, q):
    """KL(p || q) = sum_a p(a) log(p(a) / q(a)). Terms with p(a) = 0 contribute 0. Returns a float."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    ### START CODE HERE ### (≈ 2 lines)
    nz = p > 0  #>> nz = None   # where p(a) > 0
    kl = (p[nz] * np.log(p[nz] / q[nz])).sum()  #>> kl = None
    ### END CODE HERE ###
    return float(kl)

#%%
tests.test_sft_loss_on_distribution(sft_loss_on_distribution, kl_divergence)

#%% md
The table from the page: SFT prefers the model that copies the data, and strongly penalizes the model that commits to the correct answer A.

#%%
pi_D = np.array([0.5, 0.3, 0.2])
print(f"{'model':28s} {'SFT loss':>8s} {'KL':>7s} {'accuracy':>9s}")
for name, p in [("(0.5, 0.3, 0.2), copies", [0.5, 0.3, 0.2]), ("uniform", [1/3, 1/3, 1/3]),
                ("(0.98, 0.01, 0.01), commits", [0.98, 0.01, 0.01])]:
    p = np.array(p)
    print(f"{name:28s} {sft_loss_on_distribution(pi_D, p):8.3f} {kl_divergence(pi_D, p):7.3f} {p[0]:9.2f}")

#%% md
## 2. The data: prompts, responses and the loss mask

We use GSM8K grade-school math. The **base** model has no chat template, so the prompt $s_0$ is plain text, `Question: ...\nAnswer:`, and the response $\mathbf a$ is the worked solution ending in `#### <number>`, followed by the end-of-sequence token `<|endoftext|>` (learning to emit it is how the model learns to stop).

#%%
train, test = load_gsm8k()
tok = load_tokenizer()
sft_data = [train[i] for i in SFT_IDX]          # 400 problems with human-written solutions
ex = sft_data[0]
print(format_prompt(ex["question"]) + format_response(ex["solution"]) + tok.eos_token)

#%% md
### Exercise 2: `build_example`

Turn one (question, solution) pair into a training example:

- `input_ids`: the token ids of the prompt, then of the response, then `tok.eos_token_id`;
- `labels`: the same list, except that every **prompt** position is `-100`, the value PyTorch's cross-entropy ignores. The loss is on response tokens only.

Use `format_prompt(question)` and `format_response(solution)`, and `tok(text)["input_ids"]` to tokenize. Tokenize the prompt and the response **separately** (so you know where the prompt ends).

#%%
def build_example(question, solution):
    """Returns {"input_ids": list[int], "labels": list[int]} of equal length; labels are -100 on the prompt."""
    ### START CODE HERE ### (≈ 3 lines)
    p_ids = tok(format_prompt(question))["input_ids"]  #>> p_ids = None   # prompt token ids
    r_ids = tok(format_response(solution))["input_ids"] + [tok.eos_token_id]  #>> r_ids = None   # response ids + <eos>
    example = {"input_ids": p_ids + r_ids, "labels": [-100] * len(p_ids) + r_ids}  #>> example = None
    ### END CODE HERE ###
    return example

#%%
tests.test_build_example(build_example, tok)

e = build_example(ex["question"], ex["solution"])
n_prompt = sum(l == -100 for l in e["labels"])
print(f"\n{len(e['input_ids'])} tokens: {n_prompt} prompt (masked) + {len(e['input_ids']) - n_prompt} response")
print(f"{'pos':>4}  {'token':<14} label")
for i in list(range(n_prompt - 3, n_prompt + 4)) + list(range(len(e["input_ids"]) - 3, len(e["input_ids"]))):
    print(f"{i:>4}  {tok.decode([e['input_ids'][i]])!r:<14} {e['labels'][i]}")

#%% md
## 3. $\log\pi_\theta(a_t\mid s_t)$ from one forward pass

A causal language model reads the whole sequence at once (teacher forcing) and outputs logits of shape `(B, L, V)`: the logits at position $i$ are the model's prediction for the token at position $i+1$. So the log-probability of the token at position $i+1$ is read off position $i$:

$$\log\pi_\theta(x_{i+1}\mid x_{\le i})=\big[\log\mathrm{softmax}(z_i)\big]_{x_{i+1}},\qquad i=0,\dots,L-2.$$

### Exercise 3: `token_logprobs`

Given `logits` of shape `(B, L, V)` and `input_ids` of shape `(B, L)`, return a `(B, L-1)` tensor whose entry `[b, i]` is the log-probability, under the logits at position `i`, of the token `input_ids[b, i+1]`.

Hints: `logits[:, :-1]` and `input_ids[:, 1:]` line the positions up; use `.log_softmax(-1)` (in float32: call `.float()` first) and `torch.gather` along the last dimension (`.gather(-1, idx.unsqueeze(-1)).squeeze(-1)`). Do not build a one-hot tensor: with $V\approx151{,}936$ it would not fit.

#%%
def token_logprobs(logits, input_ids):
    """logits: (B, L, V) float; input_ids: (B, L) long. Returns (B, L-1): log-prob of input_ids[:, i+1] at position i."""
    ### START CODE HERE ### (≈ 3 lines)
    logp = logits[:, :-1].float().log_softmax(-1)  #>> logp = None      # (B, L-1, V)
    targets = input_ids[:, 1:]  #>> targets = None   # (B, L-1)
    out = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  #>> out = None
    ### END CODE HERE ###
    return out

#%%
tests.test_token_logprobs(token_logprobs)

#%% md
Now on the real model, with the page's example: prompt `2+2=`, response `4<|endoftext|>`. The loss of this response is $-\log\pi_\theta(\texttt{4}\mid\texttt{2+2=})-\log\pi_\theta(\langle\text{eos}\rangle\mid\texttt{2+2=4})$.

#%%
model = load_model()      # Qwen2.5-0.5B base, float32
print(f"model parameters: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")
p_ids = tok("2+2=")["input_ids"]
r_ids = tok("4")["input_ids"] + [tok.eos_token_id]
x = torch.tensor([p_ids + r_ids], device=DEVICE)
with torch.no_grad():
    lp = token_logprobs(model(x).logits, x)[0]       # (L-1,)
total = 0.0
for t, a in enumerate(r_ids):
    i = len(p_ids) - 1 + t                           # position whose logits predict response token t
    total -= lp[i].item()
    print(f"pi({tok.decode([a])!r:>17} | {tok.decode(x[0, :i+1])!r:<8}) = {lp[i].exp().item():.4f}   "
          f"-log p = {-lp[i].item():.3f}")
print(f"loss = {total:.3f} nats   (a uniform model would pay ln {len(tok)} = {math.log(len(tok)):.1f} per token)")

#%% md
## 4. The SFT loss

$$\mathcal L_{\text{SFT}}(\theta)=-\mathbb E_{(s_0,\mathbf a)\sim\mathcal D}\Big[\sum_{t=0}^{T-1}\log\pi_\theta(a_t\mid s_t)\Big].$$

In code the batch holds `labels` with `-100` on prompt and padding positions. There are [two ways to average](https://machinelearningcoban.com/posttrainingllm/sft#sec:sft-averaging):

- `average="token"`: divide the summed loss by the number of response tokens in the batch (every token weighs the same; what `F.cross_entropy(..., ignore_index=-100)` does);
- `average="sequence"`: average over the tokens of each sequence first, then over sequences (every example weighs the same).

### Exercise 4: `sft_loss`

Use your `token_logprobs`. Labels are shifted like the ids: the loss term at position `i` belongs to `labels[:, i+1]`. Since `-100` is not a valid token id, gather with `labels.clamp(min=0)` and multiply by the mask afterwards.

#%%
def sft_loss(logits, labels, average="token"):
    """logits: (B, L, V); labels: (B, L) with -100 where there is no loss. Returns a scalar tensor."""
    ### START CODE HERE ### (≈ 6 lines)
    mask = (labels[:, 1:] != -100).float()  #>> mask = None                  # (B, L-1): 1 on response tokens
    logp = token_logprobs(logits, labels.clamp(min=0))  #>> logp = None      # (B, L-1)
    if average == "token":  #>> if average == "token":
        loss = -(logp * mask).sum() / mask.sum()  #>> loss = None
    else:  # "sequence"  #>> else:  # "sequence"
        loss = (-(logp * mask).sum(1) / mask.sum(1)).mean()  #>> loss = None
    ### END CODE HERE ###
    return loss

#%%
tests.test_sft_loss(sft_loss)

#%% md
## 5. The gradient: prediction minus target

For one position with logits $z$ and correct token $a$, $\dfrac{\partial}{\partial z}\big(-\log\mathrm{softmax}(z)_a\big)=\mathrm{softmax}(z)-e_a$.

### Exercise 5: `ce_grad_logits`

Return that gradient **by the formula** (no autograd). The test compares it with autograd. The policy gradient meets the same vector with the opposite sign as [the score](https://machinelearningcoban.com/posttrainingllm/policy-gradient#the-score-of-a-softmax-policy), $\nabla_z\log\pi(a)=e_a-\pi$.

#%%
def ce_grad_logits(z, a):
    """z: (V,) logits, a: int target. Returns the (V,) gradient of -log softmax(z)[a] with respect to z."""
    ### START CODE HERE ### (≈ 2 lines)
    grad = z.softmax(-1).clone()  #>> grad = None
    grad[a] -= 1.0
    ### END CODE HERE ###
    return grad

#%%
tests.test_ce_grad_logits(ce_grad_logits)

# On the real model: the logits that predict the answer to "2+2=".
z = model(x).logits[0, len(p_ids) - 1].detach().float()
g = ce_grad_logits(z, r_ids[0])
for name in ["3", "4", "5"]:
    print(f"logit of {name!r}: probability {z.softmax(-1)[tok(name)['input_ids'][0]].item():.3f}, "
          f"gradient {g[tok(name)['input_ids'][0]].item():+.4f}")
del z, g; free_memory()

#%% md
## 6. Fine-tune Qwen2.5-0.5B with your loss

Everything below is written for you and calls your `build_example` and `sft_loss`. First the base model's accuracy on the first 100 GSM8K test problems (greedy decoding). Two checks:

- the **answer key** (the reward $R$ of the later notebooks): the response must end in `#### <number>` with the right number;
- **lenient**: any final number counts, format or not.

#%%
N_EVAL = 100

def lenient_accuracy(comps, rows):
    return sum(lenient_correct(c, r["answer"]) for c, r in zip(comps, rows)) / len(comps)

with Timer("base model evaluation"):
    base_acc, base_comps = evaluate(model, tok, test, n=N_EVAL)
base_lenient = lenient_accuracy(base_comps, test)
print(f"base model: answer key {base_acc:.0%}, lenient {base_lenient:.0%}")
print("-" * 80); print(base_comps[0][:400])

#%% md
The training loop: one pass over the 400 examples in batches of 8 (four micro-batches of 2 with gradient accumulation; the full logits tensor is large), AdamW with learning rate $10^{-5}$, linear warmup and decay, gradient clipping at 1. Memory is printed after the first step.

#%%
EPOCHS, BATCH, MICRO, LR, WARMUP = 1, 8, 2, 1e-5, 5
examples = [build_example(r["question"], r["solution"]) for r in sft_data]
heldout = [build_example(r["question"], r["solution"]) for r in test[-100:]]   # never evaluated on

def batch_loss(exs):
    ids, labels, attn = collate(tok, exs)
    logits = model(input_ids=ids, attention_mask=attn).logits
    return sft_loss(logits, labels)

@torch.no_grad()
def heldout_loss():
    model.eval()
    return sum(batch_loss(heldout[i:i + MICRO]).item() for i in range(0, len(heldout), MICRO)) / (len(heldout) // MICRO)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
n_steps = EPOCHS * len(examples) // BATCH
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / WARMUP, (n_steps - s) / (n_steps - WARMUP)))
log = {"step": [], "loss": [], "heldout_step": [0], "heldout": [heldout_loss()]}
print(f"held-out loss before training: {log['heldout'][0]:.3f}")

with Timer("training"):
    step = 0
    for epoch in range(EPOCHS):
        order = random.Random(epoch).sample(range(len(examples)), len(examples))
        for i in range(0, len(order), BATCH):
            model.train()
            batch, total = order[i:i + BATCH], 0.0
            for k in range(0, len(batch), MICRO):
                loss = batch_loss([examples[j] for j in batch[k:k + MICRO]]) * MICRO / len(batch)
                loss.backward(); total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            free_memory()
            log["step"].append(step); log["loss"].append(total)
            if step == 1:
                memory("after the first step")
            if step % 10 == 0:
                log["heldout_step"].append(step); log["heldout"].append(heldout_loss())
                print(f"step {step:3d}  train loss {total:.3f}  held-out loss {log['heldout'][-1]:.3f}")
del opt; free_memory()

#%%
with Timer("SFT model evaluation"):
    sft_acc, sft_comps = evaluate(model, tok, test, n=N_EVAL)
sft_lenient = lenient_accuracy(sft_comps, test)
print(f"{N_EVAL} test problems   answer key   lenient")
print(f"base model         {base_acc:9.0%}  {base_lenient:8.0%}")
print(f"SFT model          {sft_acc:9.0%}  {sft_lenient:8.0%}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(log["step"], log["loss"], alpha=0.5, label="train (per batch)")
ax[0].plot(log["heldout_step"], log["heldout"], "o-", label="held-out")
ax[0].set_xlabel("step"); ax[0].set_ylabel("SFT loss (nats per token)"); ax[0].legend(); ax[0].set_title("Loss")
ax[1].bar(["base", "SFT"], [100 * base_acc, 100 * sft_acc], label="answer key")
ax[1].bar(["base", "SFT"], [100 * base_lenient, 100 * sft_lenient], fill=False, edgecolor="k", label="lenient")
ax[1].set_ylabel(f"% of {N_EVAL} test problems"); ax[1].set_ylim(0, 100); ax[1].legend(); ax[1].set_title("Accuracy")
plt.tight_layout(); plt.show()

#%% md
**What to look for.** The answer-key accuracy jumps because the model learns the `#### <number>` format within a few steps; the lenient accuracy barely moves. SFT teaches the form of the demonstrations, not more arithmetic: the [demonstration ceiling](https://machinelearningcoban.com/posttrainingllm/sft#prop:sft-ceiling). The next notebook, `rejection_sampling`, starts from this model and lets it learn from its own samples.

#%%
i = next(k for k, (c, r) in enumerate(zip(sft_comps, test)) if answer_key(c, r["answer"]))
print("Question:", test[i]["question"]); print("\nSFT model:", sft_comps[i].strip())
print("\nBase model:", base_comps[i].strip()[:500])

#%%
path = os.path.join(PRACTICE_CKPT, "sft")
model.save_pretrained(path); tok.save_pretrained(path)
json.dump({"base_acc": base_acc, "sft_acc": sft_acc, "base_lenient": base_lenient, "sft_lenient": sft_lenient,
           "log": log}, open(os.path.join(path, "results.json"), "w"))
print("saved to", os.path.relpath(path, NOTEBOOKS))
memory("end")
