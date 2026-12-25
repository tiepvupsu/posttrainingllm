"""Plumbing for the practice notebooks: paths, checkpoints, batching, rollouts.

Nothing here is an exercise. A few functions are worked solutions of exercises from an earlier
notebook (marked "solution of ..."), so that a later notebook does not depend on your version.
Do the notebooks in order and you will have written each of them yourself first.
"""
import os
import sys

NOTEBOOKS = os.path.dirname(os.path.abspath(__file__))
if NOTEBOOKS not in sys.path:
    sys.path.insert(0, NOTEBOOKS)

from common import *  # noqa: E402,F401,F403  (import before transformers: sets the HF environment)
from common import CKPT_DIR, DATA_DIR, DEVICE, format_prompt, load_model, memory, free_memory  # noqa: E402

import torch  # noqa: E402

PRACTICE_CKPT = CKPT_DIR   # checkpoints written by the notebooks
PRACTICE_DATA = DATA_DIR   # samples written by the notebooks
os.makedirs(PRACTICE_DATA, exist_ok=True)


def sft_checkpoint():
    """The SFT model that the other notebooks start from, saved by sft.ipynb."""
    path = os.path.join(PRACTICE_CKPT, "sft")
    if os.path.exists(os.path.join(path, "config.json")):
        print("SFT model:", os.path.relpath(path, NOTEBOOKS))
        return path
    raise FileNotFoundError("No SFT checkpoint yet: run sft.ipynb (or solutions/sft.ipynb) to the end first.")


# ---------------------------------------------------------------------------
# Batching (prompt, response) pairs
# ---------------------------------------------------------------------------
def build_example(tok, question, response):
    """Solution of sft.ipynb, Exercise 2: token ids of prompt + response + <eos>, labels -100 on the prompt."""
    p_ids = tok(format_prompt(question))["input_ids"]
    r_ids = tok(response)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": p_ids + r_ids, "labels": [-100] * len(p_ids) + r_ids}


def collate(tok, examples):
    """Right-pad a list of build_example outputs into (input_ids, labels, attention_mask) on the device."""
    L = max(len(x["input_ids"]) for x in examples)
    ids = torch.full((len(examples), L), tok.pad_token_id)
    labels = torch.full((len(examples), L), -100)
    attn = torch.zeros((len(examples), L), dtype=torch.long)
    for i, x in enumerate(examples):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"])
        labels[i, :n] = torch.tensor(x["labels"])
        attn[i, :n] = 1
    return ids.to(DEVICE), labels.to(DEVICE), attn.to(DEVICE)


def sft_loss_lean(model, ids, labels, attn):
    """Solution of sft.ipynb (Exercises 3-4), written to save memory: the output layer (896 -> 151,936) is applied
    only at response positions, so the full logits tensor is never built."""
    h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
    h, labels = h[:, :-1], labels[:, 1:]                   # position t predicts token t+1
    mask = labels != -100
    logits = model.lm_head(h[mask]).float()
    return -logits.log_softmax(-1).gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1).mean()


# ---------------------------------------------------------------------------
# Prompt + response batches for the policy-gradient notebooks
# ---------------------------------------------------------------------------
def encode_pairs(tok, prompts, responses):
    """Lay out B (prompt, response) pairs for one forward pass.

    Prompts are left-padded to a common length P, responses right-padded to length T, and each response ends
    with <eos>. Returns ids (B, P+T), attn (B, P+T), mask (B, T) = 1 on real response tokens, and P."""
    p_ids = [tok(p)["input_ids"] for p in prompts]
    r_ids = [tok(r)["input_ids"] + [tok.eos_token_id] for r in responses]
    P, T = max(map(len, p_ids)), max(map(len, r_ids))
    B = len(prompts)
    ids = torch.full((B, P + T), tok.pad_token_id)
    attn = torch.zeros((B, P + T), dtype=torch.long)
    for i, (p, r) in enumerate(zip(p_ids, r_ids)):
        ids[i, P - len(p):P] = torch.tensor(p); attn[i, P - len(p):P] = 1
        ids[i, P:P + len(r)] = torch.tensor(r); attn[i, P:P + len(r)] = 1
    mask = attn[:, P:].float()
    return ids.to(DEVICE), attn.to(DEVICE), mask.to(DEVICE), P


def response_logprobs(model, ids, attn, P, with_entropy=False):
    """log pi_theta(a_t | s_t) for every response token ids[:, P:], from one forward pass (teacher forcing).

    Only the logits that predict response tokens are computed (logits_to_keep), which keeps memory low.
    Returns a (B, T) tensor (and the per-token entropy of pi_theta(. | s_t) if asked). Padding positions hold
    garbage: multiply by the response mask."""
    pos = (attn.cumsum(-1) - 1).clamp(min=0)                 # position ids that ignore the left padding
    T = ids.shape[1] - P
    out = model(input_ids=ids, attention_mask=attn, position_ids=pos, logits_to_keep=T + 1)
    logp_all = out.logits[:, :-1].float().log_softmax(-1)     # logits at P-1+t predict response token t
    logp = logp_all.gather(-1, ids[:, P:].unsqueeze(-1)).squeeze(-1)
    if with_entropy:
        return logp, -(logp_all.exp() * logp_all).sum(-1)
    return logp


@torch.no_grad()
def rollout(model, tok, questions, G, max_new_tokens=256, temperature=1.0):
    """Sample G responses for each question at the given temperature (no top-k / top-p).

    Returns a dict with ids (B, P+T), attn, mask (B, T) on the response tokens (up to and excluding the first <eos>),
    P, and the decoded response texts; B = len(questions) * G, the G samples of one question are consecutive."""
    model.eval()
    prompts = [format_prompt(q) for q in questions for _ in range(G)]
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    P = enc["input_ids"].shape[1]
    ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                         top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                         stop_strings=["\nQuestion:", "\n\n"], tokenizer=tok)
    resp = ids[:, P:]
    is_end = resp == tok.pad_token_id                         # pad and <eos> share an id in Qwen2.5
    first_end = torch.where(is_end.any(1), is_end.float().argmax(1),
                            torch.full((len(resp),), resp.shape[1], device=DEVICE, dtype=torch.long))
    mask = (torch.arange(resp.shape[1], device=DEVICE)[None] < first_end[:, None]).float()
    attn = torch.cat([enc["attention_mask"], mask.long()], 1)
    texts = tok.batch_decode(resp, skip_special_tokens=True)
    return {"ids": ids, "attn": attn, "mask": mask, "P": P, "texts": texts}


class Timer:
    """with Timer("sampling"): ...  prints the wall-clock time of the block."""
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        import time
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        import time
        self.secs = time.time() - self.t0
        print(f"[{self.name}: {self.secs / 60:.1f} min]")
