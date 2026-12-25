"""Shared plumbing for the practice notebooks: data, prompts, answer checking, generation.

Only the boring parts live here: loading GSM8K, formatting prompts, pulling the final
number out of a response, batched generation and accuracy. Everything the site teaches
(the SFT loss, the keep/discard filter, the KL estimators, GRPO) is an exercise in the notebooks.
"""
import gc
import os
import re
import random

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # public model and data: no token needed
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B"  # the base (pretrained, not instruction-tuned) model
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")  # trained models are saved here (git-ignored)
DATA_DIR = os.path.join(HERE, "data")         # generated samples (git-ignored)

# Data split used by all the notebooks (GSM8K train has 7,473 problems).
#   SFT_IDX : human-written solutions used for SFT (notebook sft)
#   RS_IDX  : problems the SFT model practices on (notebook rejection_sampling)
#   RL_IDX  : prompts for RL (notebooks kl_penalty and grpo)
_perm = random.Random(0).sample(range(7473), 7473)
SFT_IDX = _perm[:400]
RS_IDX = _perm[400:900]
RL_IDX = _perm[900:1400]
N_TEST = 200  # first 200 GSM8K test problems for evaluation


# ---------------------------------------------------------------------------
# Memory (on Apple silicon, CPU and GPU share one pool of RAM)
# ---------------------------------------------------------------------------
_peak = [0.0]


def free_memory():
    """Return PyTorch's cached GPU buffers to the system (call after deleting big objects)."""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


def memory(tag=""):
    """Print the memory PyTorch holds on the GPU now, and the largest value seen so far.
    'tensors' is what live tensors use; 'held' adds PyTorch's cache and is what the system sees."""
    if DEVICE == "mps":
        tensors, held = torch.mps.current_allocated_memory() / 2**30, torch.mps.driver_allocated_memory() / 2**30
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    elif DEVICE == "cuda":
        tensors, held = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
    else:
        return
    _peak[0] = max(_peak[0], held)
    print(f"[memory{' ' + tag if tag else ''}] tensors {tensors:.1f} GB, "
          f"held {held:.1f} GB, peak so far {_peak[0]:.1f} GB (machine: {total:.0f} GB)")


def set_seed(seed=0):
    random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def clean_solution(text):
    """GSM8K solutions contain calculator annotations like <<48/2=24>>; drop them."""
    return re.sub(r"<<[^>]*>>", "", text).strip()


def load_gsm8k():
    ds = load_dataset("openai/gsm8k", "main", token=False)
    def rows(split):
        return [
            {"question": r["question"],
             "solution": clean_solution(r["answer"]),
             "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for r in ds[split]
        ]
    return rows("train"), rows("test")


def format_prompt(question):
    """The prompt s_0. A plain-text template: the base model has no chat template yet."""
    return f"Question: {question}\nAnswer:"


def format_response(solution):
    """The response a: a leading space, the worked solution ending in '#### <number>'."""
    return " " + solution


# ---------------------------------------------------------------------------
# Checking answers (the 'answer key' R)
# ---------------------------------------------------------------------------
_NUM = r"-?\d[\d,]*\.?\d*"


def truncate(text):
    """A base model does not know when to stop and often writes the next 'Question:'. Cut there."""
    for stop in ["\nQuestion:", "\n[Question]", "\n\n"]:
        text = text.split(stop)[0]
    return text


def extract_answer(text):
    """Final number after '####'; if there is none, the last number in the text."""
    text = truncate(text)
    m = re.search(r"####\s*(" + _NUM + ")", text)
    if m:
        s = m.group(1)
    else:
        nums = re.findall(_NUM, text)
        if not nums:
            return None
        s = nums[-1]
    s = s.replace(",", "").rstrip(".")
    return s


def has_final_answer(text):
    """True if the response ends with '#### <number>' (the trained format) after truncation."""
    return re.search(r"####\s*" + _NUM + r"\s*$", truncate(text).strip()) is not None


def is_correct(text, answer):
    pred = extract_answer(text)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(answer)) < 1e-6
    except ValueError:
        return False


def answer_key(text, answer):
    """The checker R in {0, 1} used in all notebooks: the response must end in '#### <number>'
    (the format SFT teaches) and that number must equal the reference answer."""
    return int(has_final_answer(text) and is_correct(text, answer))


def lenient_correct(text, answer):
    """A looser check for diagnosis only: any final number counts, format or not."""
    return int(is_correct(text, answer))


# ---------------------------------------------------------------------------
# Model and generation
# ---------------------------------------------------------------------------
def load_tokenizer(name=MODEL_NAME):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # left-pad prompts so that generation continues right after them
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path=MODEL_NAME, dtype=torch.float32):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(DEVICE)
    model.generation_config.pad_token_id = model.generation_config.eos_token_id
    return model


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=256, batch_size=64, temperature=0.0,
             num_return_sequences=1, progress=False):
    """Batched generation. temperature=0 is greedy decoding.
    Returns a flat list of len(prompts) * num_return_sequences completions (text only)."""
    model.eval()
    outs = []
    per_batch = max(1, batch_size // num_return_sequences)
    rng = range(0, len(prompts), per_batch)
    if progress:
        from tqdm.auto import tqdm
        rng = tqdm(rng, leave=False)
    for i in rng:
        batch = prompts[i:i + per_batch]
        enc = tok(batch, return_tensors="pt", padding=True).to(DEVICE)
        kw = dict(max_new_tokens=max_new_tokens, num_return_sequences=num_return_sequences,
                  pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                  stop_strings=["\nQuestion:", "\n[Question]", "\n\n"], tokenizer=tok)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        out = model.generate(**enc, **kw)
        new = out[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
    return outs


def evaluate(model, tok, test, n=N_TEST, **kw):
    """Greedy accuracy (answer_key) on the first n test problems. Returns (accuracy, completions)."""
    prompts = [format_prompt(r["question"]) for r in test[:n]]
    comps = generate(model, tok, prompts, **kw)
    acc = sum(answer_key(c, r["answer"]) for c, r in zip(comps, test[:n])) / n
    free_memory()
    return acc, comps
