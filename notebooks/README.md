# Practice notebooks

Fill-in-the-blank notebooks for [Post-Training LLMs from First Principles](https://machinelearningcoban.com/posttrainingllm/).
The data loading, model, training loops, evaluation and plots are written; you write only the core functions, between
`### START CODE HERE ###` and `### END CODE HERE ###`. A test cell under each one prints ✅ or what is wrong.
Worked solutions, with the outputs of a full run, are in [`solutions/`](solutions/).

They use **Qwen2.5-0.5B** (the base model) and the **GSM8K** grade-school math problems.

| Notebook | Pages | You implement | Runtime* |
|:--|:--|:--|:--|
| [`sft`](sft.ipynb) ([solution](solutions/sft.ipynb)) | [The next-token model](https://machinelearningcoban.com/posttrainingllm/next-token), [Supervised fine-tuning](https://machinelearningcoban.com/posttrainingllm/sft) | the SFT loss and KL on the running example, the prompt mask, token log-probabilities, the masked loss, its gradient; then fine-tune on 400 solutions | 5 min |
| [`rejection_sampling`](rejection_sampling.ipynb) ([solution](solutions/rejection_sampling.ipynb)) | [Sampling](https://machinelearningcoban.com/posttrainingllm/training-samples), [Rejection sampling](https://machinelearningcoban.com/posttrainingllm/rejection-sampling) | temperature, pass@k, the keep step; then one round of expert iteration | 13 min |
| [`policy_gradient`](policy_gradient.ipynb) ([solution](solutions/policy_gradient.ipynb)) | [The Policy Gradient](https://machinelearningcoban.com/posttrainingllm/policy-gradient-intro), all pages | the softmax score, the exact gradient, REINFORCE, baselines, rejection sampling as a policy gradient on the real model, exploration, importance weights | under 1 min |
| [`kl_penalty`](kl_penalty.ipynb) ([solution](solutions/kl_penalty.ipynb)) | [Staying Close to the Starting Model](https://machinelearningcoban.com/posttrainingllm/staying-close), all pages | forward and reverse KL, the closed-form optimum, the k1 and k3 estimators, the basic RL loop | 1 min |
| [`grpo`](grpo.ipynb) ([solution](solutions/grpo.ipynb)) | [Verifiable rewards](https://machinelearningcoban.com/posttrainingllm/rlvr), [GRPO](https://machinelearningcoban.com/posttrainingllm/grpo) | the verifier, group advantages, the GRPO loss; then 30 GRPO steps with LoRA | 24 min |

\* On an Apple M1 Max with 32 GB, plugged in; peak memory was 7.5 to 10 GB. An NVIDIA GPU is used if there is one, but
the notebooks have not been timed on one. On a CPU only the small exercises are practical, not the training parts.

## Setup

Python 3.10 or later.

```bash
git clone https://github.com/tiepvupsu/posttrainingllm.git
cd posttrainingllm/notebooks
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

The first run downloads the model (about 1 GB) and GSM8K from the Hugging Face Hub. No account or token is needed.

## Order

Start with `sft`: its last cell saves the fine-tuned model to `checkpoints/sft/`, and the other four notebooks load it.
To skip ahead, run `solutions/sft.ipynb` instead; it saves the same model. Run `rejection_sampling` before
`policy_gradient`, which reuses its samples (or draws a few of its own if they are missing).

## Files

- `common.py`: data loading, prompt format, answer checking, generation.
- `utils.py`: batching, rollouts and log-probabilities. A few of its functions are solutions of earlier exercises, so a
  later notebook does not depend on your version: do not read it before you have done them.
- `tests.py`: the tests under each exercise.

The code is licensed under [MIT](../LICENSE-CODE).
