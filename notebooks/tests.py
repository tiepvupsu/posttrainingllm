"""Unit tests for the practice notebooks. Each test takes your function, runs small cases whose answers are
known (mostly the site's worked examples, or PyTorch's built-in functions), and prints what passed or failed.
"""
import math
import traceback

import numpy as np
import torch
import torch.nn.functional as F


class _Report:
    def __init__(self, name):
        self.name, self.fails = name, []

    def check(self, cond, msg):
        if not cond:
            self.fails.append(msg)
        return cond

    def close(self, got, want, msg, tol=1e-4):
        def arr(x):
            return np.asarray(x.detach().float().cpu() if torch.is_tensor(x) else x, dtype=float)
        w = arr(want)
        try:
            g = arr(got)
            ok = g.shape == w.shape and np.allclose(g, w, atol=tol, rtol=tol)
            shown = np.round(g, 4).tolist()
        except Exception:  # None, wrong type, ...
            ok, shown = False, repr(got)
        if not ok:
            self.fails.append(f"{msg}: expected {np.round(w, 4).tolist()}, got {shown}")
        return ok

    def done(self):
        if self.fails:
            print(f"❌ {self.name}: {len(self.fails)} check(s) failed")
            for f in self.fails:
                print("   -", f)
        else:
            print(f"✅ {self.name}: all tests passed")
        return not self.fails


def _run(name, body):
    rep = _Report(name)
    try:
        body(rep)
    except Exception:
        rep.fails.append("raised an exception:\n" + traceback.format_exc(limit=-1))
    return rep.done()


# =====================================================================================
# sft
# =====================================================================================
def test_sft_loss_on_distribution(sft_loss_on_distribution, kl_divergence):
    def body(r):
        pi_D = np.array([0.5, 0.3, 0.2])
        for p, loss, kl in [([0.5, 0.3, 0.2], 1.030, 0.0), ([1/3, 1/3, 1/3], 1.099, 0.069),
                            ([0.98, 0.01, 0.01], 2.313, 1.283)]:
            r.close(sft_loss_on_distribution(pi_D, np.array(p)), loss, f"SFT loss of {p}", tol=1e-3)
            r.close(kl_divergence(pi_D, np.array(p)), kl, f"KL(pi_D || {p})", tol=1e-3)
        r.close(kl_divergence([1.0, 0.0], [0.5, 0.5]), math.log(2), "KL([1, 0] || [0.5, 0.5]) (0 log 0 = 0)")
        h = -(pi_D * np.log(pi_D)).sum()
        q = np.array([0.2, 0.2, 0.6])
        r.close(sft_loss_on_distribution(pi_D, q), h + kl_divergence(pi_D, q), "CE = entropy + KL")
    return _run("sft_loss_on_distribution / kl_divergence", body)


def test_build_example(build_example, tok):
    def body(r):
        q, s = "What is 2+2?", "2+2=4\n#### 4"
        e = build_example(q, s)
        r.check(isinstance(e, dict) and {"input_ids", "labels"} <= set(e), "should return a dict with input_ids, labels")
        ids, lab = list(e["input_ids"]), list(e["labels"])
        p_ids = tok(f"Question: {q}\nAnswer:")["input_ids"]
        r_ids = tok(" " + s)["input_ids"] + [tok.eos_token_id]
        r.check(len(ids) == len(lab), f"input_ids and labels must have the same length ({len(ids)} vs {len(lab)})")
        r.check(ids == p_ids + r_ids, "input_ids should be prompt ids + response ids + eos id "
                "(use format_prompt / format_response, tokenized separately)")
        r.check(ids[-1] == tok.eos_token_id, "the last token should be tok.eos_token_id")
        r.check(lab[:len(p_ids)] == [-100] * len(p_ids), "labels should be -100 on every prompt position")
        r.check(lab[len(p_ids):] == r_ids, "labels should equal input_ids on the response (including eos)")
    return _run("build_example", body)


def test_token_logprobs(token_logprobs):
    def body(r):
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(2, 5, 11, generator=g)
        ids = torch.randint(0, 11, (2, 5), generator=g)
        out = token_logprobs(logits, ids)
        r.check(tuple(out.shape) == (2, 4), f"shape should be (B, L-1) = (2, 4), got {tuple(out.shape)}")
        want = -F.cross_entropy(logits[:, :-1].reshape(-1, 11), ids[:, 1:].reshape(-1), reduction="none").view(2, 4)
        r.close(out, want, "values (compared with -F.cross_entropy)")
        r.check(bool((out <= 0).all()), "log-probabilities must be <= 0")
        # hand example: two tokens, uniform logits -> log(1/2)
        r.close(token_logprobs(torch.zeros(1, 2, 2), torch.tensor([[0, 1]])), [[math.log(0.5)]], "uniform logits")
    return _run("token_logprobs", body)


def test_sft_loss(sft_loss):
    def body(r):
        g = torch.Generator().manual_seed(1)
        logits = torch.randn(3, 6, 7, generator=g)
        labels = torch.randint(0, 7, (3, 6), generator=g)
        labels[0, :3] = -100; labels[1, :2] = -100; labels[1, 5] = -100; labels[2, :4] = -100
        want = F.cross_entropy(logits[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1), ignore_index=-100)
        r.close(sft_loss(logits, labels), want, "average='token' (compared with F.cross_entropy, ignore_index=-100)")
        per = F.cross_entropy(logits[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1), ignore_index=-100,
                              reduction="none").view(3, 5)
        m = (labels[:, 1:] != -100).float()
        r.close(sft_loss(logits, labels, average="sequence"), ((per * m).sum(1) / m.sum(1)).mean(),
                "average='sequence' (mean over each sequence's tokens, then over sequences)")
        out = sft_loss(logits, labels)
        r.check(out.dim() == 0, "should return a scalar tensor")
    return _run("sft_loss", body)


def test_ce_grad_logits(ce_grad_logits):
    def body(r):
        z = torch.tensor([0.5, 2.0, -1.0, 0.0], requires_grad=True)
        (-z.log_softmax(-1)[1]).backward()
        r.close(ce_grad_logits(z.detach(), 1), z.grad, "compared with autograd")
        # The page's example: probabilities (0.05, 0.9, 0.05) over {3, 4, 5}, target "4"
        zz = torch.log(torch.tensor([0.05, 0.9, 0.05]))
        r.close(ce_grad_logits(zz, 1), [0.05, -0.1, 0.05], "page's example (0.05, 0.9, 0.05), target 4")
    return _run("ce_grad_logits", body)


# =====================================================================================
# rejection_sampling
# =====================================================================================
def test_apply_temperature(apply_temperature):
    def body(r):
        z = torch.tensor([2.0, 1.0, 0.0])
        r.close(apply_temperature(z, 1.0), z.softmax(-1), "kappa = 1 is the plain softmax")
        r.close(apply_temperature(z, 0.5), (2 * z).softmax(-1), "kappa = 0.5 divides the logits by 0.5")
        r.close(apply_temperature(z, 0), [1.0, 0.0, 0.0], "kappa = 0 is greedy (one-hot on the argmax)")
        zz = torch.tensor([[0.0, 3.0, 1.0], [5.0, 0.0, 0.0]])
        r.close(apply_temperature(zz, 0), [[0, 1, 0], [1, 0, 0]], "kappa = 0 on a batch of logits")
        r.close(apply_temperature(zz, 2.0).sum(-1), [1.0, 1.0], "rows sum to 1")
    return _run("apply_temperature", body)


def test_pass_at_k(pass_at_k):
    def body(r):
        r.close(pass_at_k(8, 0, 1), 0.0, "pass_at_k(8, 0, 1)")
        r.close(pass_at_k(8, 0, 8), 0.0, "pass_at_k(8, 0, 8)")
        r.close(pass_at_k(8, 2, 1), 0.25, "pass_at_k(8, 2, 1) = c/n")
        r.close(pass_at_k(8, 2, 2), 1 - 15 / 28, "pass_at_k(8, 2, 2) = 1 - C(6,2)/C(8,2)")
        r.close(pass_at_k(8, 1, 4), 0.5, "pass_at_k(8, 1, 4)")
        r.close(pass_at_k(8, 2, 7), 1.0, "pass_at_k(8, 2, 7): n - c < k")
        r.close(pass_at_k(8, 8, 3), 1.0, "pass_at_k(8, 8, 3)")
    return _run("pass_at_k", body)


def test_keep_passing(keep_passing):
    def body(r):
        samples = [
            {"question": "q1", "completions": ["a", "b", "a", "c", "d", "e"], "rewards": [1, 0, 1, 1, 1, 1]},
            {"question": "q2", "completions": ["x", "y"], "rewards": [0, 0]},
            {"question": "q3", "completions": ["u", "v", "w"], "rewards": [0, 1, 1]},
        ]
        got = keep_passing(samples, max_per_prompt=3)
        r.check(got == [("q1", "a"), ("q1", "c"), ("q1", "d"), ("q3", "v"), ("q3", "w")],
                f"max_per_prompt=3: expected [('q1','a'), ('q1','c'), ('q1','d'), ('q3','v'), ('q3','w')], got {got}")
        got = keep_passing(samples, max_per_prompt=10)
        r.check(got == [("q1", "a"), ("q1", "c"), ("q1", "d"), ("q1", "e"), ("q3", "v"), ("q3", "w")],
                f"duplicates removed, order kept: got {got}")
    return _run("keep_passing", body)


# =====================================================================================
# policy_gradient
# =====================================================================================
PI_SFT = np.array([0.5, 0.3, 0.2])


def test_update_mean(update_mean):
    def body(r):
        m, want = 0.0, [1.0, 0.5, 2 / 3, 0.5]
        for n, (x, w) in enumerate(zip([1, 0, 1, 0], want), start=1):
            m = update_mean(m, n, x)
            r.close(m, w, f"after reward {n}")
        r.close(update_mean(3.0, 1, 7.0), 7.0, "n = 1 forgets the old value")
    return _run("update_mean", body)


def test_regret(regret):
    def body(r):
        mu = np.array([0.7, 0.5, 0.2])
        r.close(regret(np.array([80, 15, 5]), mu), 5.5, "page's example (80, 15, 5)")
        r.close(regret(np.array([100, 0, 0]), mu), 0.0, "always the best arm")
        r.close(regret(np.array([0, 0, 10]), np.array([0.2, 0.9, 0.4])), 5.0, "best arm need not be the first")
    return _run("regret", body)


def test_softmax_score(softmax, softmax_score):
    def body(r):
        r.close(softmax(np.log(PI_SFT)), PI_SFT, "softmax(log pi) = pi")
        r.close(softmax(np.array([1000.0, 1000.0])), [0.5, 0.5], "large logits (subtract the max)")
        r.close(softmax_score(PI_SFT, 0), [0.5, -0.3, -0.2], "e_A - pi")
        r.close(softmax_score(PI_SFT, 2), [-0.5, -0.3, 0.8], "e_C - pi")
    return _run("softmax / softmax_score", body)


def test_exact_gradient(exact_gradient, softmax_score):
    def body(r):
        r.close(exact_gradient(PI_SFT, np.array([1.0, 0, 0])), [0.25, -0.15, -0.10], "answer key")
        r.close(exact_gradient(PI_SFT, np.array([0.7, 0.5, 0.2])), [0.08, -0.012, -0.068], "noisy example")
        mu = np.array([0.3, 0.9, 0.1])
        avg = sum(PI_SFT[a] * mu[a] * softmax_score(PI_SFT, a) for a in range(3))
        r.close(exact_gradient(PI_SFT, mu), avg, "equals E[R (e_a - pi)]")
    return _run("exact_gradient", body)


def test_reinforce_step(reinforce_step):
    def body(r):
        th = np.log(PI_SFT)
        r.close(reinforce_step(th, 0, 1.0, 1.0) - th, [0.5, -0.3, -0.2], "A sampled, R = 1, eta = 1")
        r.close(reinforce_step(th, 1, 0.0, 1.0) - th, [0, 0, 0], "R = 0, no baseline: no update")
        r.close(reinforce_step(th, 1, 0.0, 0.5, b=0.5) - th, [0.125, -0.175, 0.05], "B sampled, R = 0, b = 0.5, eta = 0.5")
    return _run("reinforce_step", body)


def test_gradient_variance(gradient_estimates, total_variance):
    def body(r):
        R = np.array([1.0, 0, 0])
        g = gradient_estimates(PI_SFT, R, 0.5)
        r.close(g, [[0.25, -0.15, -0.10], [0.25, -0.35, 0.10], [0.25, 0.15, -0.40]], "estimates with b = 0.5")
        for b, v in [(0.0, 0.095), (0.5, 0.060), (0.31, 0.037)]:
            r.close(total_variance(PI_SFT, gradient_estimates(PI_SFT, R, b)), v, f"total variance, b = {b}", tol=2e-3)
        r.close(total_variance(np.array([0.5, 0.5]), gradient_estimates(np.array([0.5, 0.5]), np.array([10., 11.]), 10.5)),
                0.0, "two answers, rewards (10, 11), b = 10.5: zero variance")
    return _run("gradient_estimates / total_variance", body)


def test_optimal_baseline(optimal_baseline):
    def body(r):
        r.close(optimal_baseline(PI_SFT, np.array([1.0, 0, 0])), 0.19 / 0.62, "page's example (0.31)", tol=1e-3)
        r.close(optimal_baseline(PI_SFT, np.array([2.0, 2.0, 2.0])), 2.0, "constant reward: b* = that constant")
    return _run("optimal_baseline", body)


def test_reinforce_losses(reinforce_loss, filtered_sft_loss):
    def body(r):
        logp = torch.tensor([-2.0, -4.0, -1.0, -3.0], requires_grad=True)
        R = torch.tensor([1.0, 0.0, 1.0, 0.0])
        r.close(reinforce_loss(logp, R), 3.0 / 4, "no baseline: -(R * logp).mean()")
        r.close(reinforce_loss(logp, R, b=0.5), -(0.5 * -2 - 0.5 * -4 + 0.5 * -1 - 0.5 * -3) / 4, "baseline 0.5")
        r.close(filtered_sft_loss(logp, R), 1.5, "mean of -logp over kept samples")
        g = torch.autograd.grad(filtered_sft_loss(logp, R), logp)[0]
        r.close(g, [-0.5, 0, -0.5, 0], "gradient of filtered SFT loss: -1/K on kept samples, 0 elsewhere")
    return _run("reinforce_loss / filtered_sft_loss", body)


def test_exploration_by_sampling(miss_probability, entropy):
    def body(r):
        r.close(miss_probability(0.01, 8), 0.99 ** 8, "p = 0.01, N = 8 (0.92 on the page)")
        r.close(miss_probability(0.5, 1), 0.5, "one sample: 1 - p")
        r.close(entropy(PI_SFT), 1.0297, "entropy of the SFT policy (1.03 nats)", tol=1e-3)
        r.close(entropy(np.full(4, 0.25)), np.log(4), "uniform over 4 answers: ln 4")
    return _run("miss_probability / entropy", body)


def test_prompt_weights(prompt_weights):
    def body(r):
        R = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        r.close(prompt_weights(R), [[0.25, 0.25, 0.25, -0.75], [0.75, -0.25, -0.25, -0.25]], "pass rates 3/4 and 1/4")
        r.close(prompt_weights(np.ones((2, 3))), np.zeros((2, 3)), "every sample passes: all weights are zero")
    return _run("prompt_weights", body)


def test_exploration(epsilon_greedy, ucb_scores):
    def body(r):
        mu_hat = np.array([[0.1, 0.9, 0.3], [0.8, 0.2, 0.1]])
        r.check(list(epsilon_greedy(mu_hat, 0.0, np.random.default_rng(0))) == [1, 0], "eps = 0 is greedy")
        a = epsilon_greedy(np.tile([0.0, 1.0, 0.0, 0.0], (20000, 1)), 0.4, np.random.default_rng(1))
        frac = (a == 1).mean()
        r.check(abs(frac - (0.6 + 0.4 / 4)) < 0.02, f"eps = 0.4, 4 arms: greedy arm chosen {frac:.3f} of the time, "
                f"expected 1 - eps + eps/K = 0.70")
        c = np.array([[1.0, 4.0]])
        r.close(ucb_scores(np.array([[0.5, 0.5]]), c, 10), 0.5 + np.sqrt(2 * np.log(10) / c), "UCB1 scores")
    return _run("epsilon_greedy / ucb_scores", body)


def test_ips_estimate(ips_estimate):
    def body(r):
        pi_b, pi_new = np.array([[0.8, 0.2], [0.5, 0.5]]), np.array([[0.2, 0.8], [1.0, 0.0]])
        s, a, rew = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), np.array([1.0, 1.0, 1.0, 0.0])
        want = (0.25 * 1 + 4 * 1 + 2 * 1 + 0 * 0) / 4
        r.close(ips_estimate(pi_new, pi_b, s, a, rew), want, "weights 0.25, 4, 2, 0")
        r.close(ips_estimate(pi_b, pi_b, s, a, rew), rew.mean(), "pi = pi_b: plain average")
    return _run("ips_estimate", body)


# =====================================================================================
# kl_penalty
# =====================================================================================
def test_forward_reverse_kl(forward_reverse_kl):
    def body(r):
        p = np.array([0.495, 0.01, 0.495])
        f1, r1 = forward_reverse_kl(p, np.array([0.98, 0.01, 0.01]))
        f2, r2 = forward_reverse_kl(p, np.array([0.34, 0.32, 0.34]))
        r.close([f1, r1], [1.59, 0.63], "q1 = (0.98, 0.01, 0.01): (forward, reverse)", tol=6e-3)
        r.close([f2, r2], [0.34, 0.85], "q2 = (0.34, 0.32, 0.34): (forward, reverse)", tol=6e-3)
        r.close(forward_reverse_kl(p, p), [0.0, 0.0], "KL(p || p) = 0")
    return _run("forward_reverse_kl", body)


def test_kl_optimum(kl_optimum):
    def body(r):
        ref, R = np.array([0.5, 0.3, 0.2]), np.array([1.0, 0.0, 0.0])
        r.close(kl_optimum(ref, R, 1.0), [0.731, 0.161, 0.108], "beta = 1", tol=2e-3)
        r.close(kl_optimum(ref, R, 1 / 3), [0.953, 0.028, 0.019], "beta = 1/3", tol=2e-3)
        r.close(kl_optimum(ref, np.zeros(3), 0.1), ref, "zero reward: pi* = pi_ref")
    return _run("kl_optimum", body)


def test_kl_estimators(kl_estimators):
    def body(r):
        pi, ref = torch.tensor([0.8, 0.1, 0.1]), torch.tensor([0.5, 0.3, 0.2])
        k1, k3 = kl_estimators(pi.log(), ref.log())
        r.close(k1, [0.470, -1.099, -0.693], "k1 values (page's table)", tol=2e-3)
        r.close(k3, [0.095, 0.901, 0.307], "k3 values (page's table)", tol=2e-3)
        r.close([(pi * k1).sum(), (pi * k3).sum()], [0.197, 0.197], "both average to KL = 0.197", tol=2e-3)
        k1, k3 = kl_estimators(torch.zeros(2, 3), torch.zeros(2, 3))
        r.close(k3, torch.zeros(2, 3), "equal models: k3 = 0 (and shape kept)")
    return _run("kl_estimators", body)


def test_basic_loop_update(basic_loop_update):
    def body(r):
        ref, R = np.array([0.5, 0.3, 0.2]), np.array([1.0, 0.0, 0.0])
        th = basic_loop_update(np.log(ref), ref, R, 1 / 3, 1.0, np.array([0, 1, 0, 2]))
        r.close(th - np.log(ref), [0.25, -0.125, -0.125], "page's example: A, B, A, C at pi = pi_ref, eta = 1")
        th0 = np.log([0.8, 0.1, 0.1])
        th = basic_loop_update(th0, ref, np.zeros(3), 1.0, 1.0, np.array([0, 1]))
        # zero reward: only the KL term acts; k1 = (0.470, -1.099), shaped = (-0.470, 1.099), adv = (-0.784, 0.784)
        want = 0.5 * (-0.78440 * np.array([0.2, -0.1, -0.1]) + 0.78440 * np.array([-0.8, 0.9, -0.1]))
        r.close(th - th0, want, "zero reward, pi = (0.8, 0.1, 0.1): the KL term pulls back toward pi_ref", tol=1e-3)
    return _run("basic_loop_update", body)


def test_kl_grad_via_reward(kl_grad_via_reward):
    def body(r):
        ref = np.array([0.5, 0.3, 0.2])
        th = np.array([1.2, -0.7, 0.1])

        def kl(t):
            p = np.exp(t - t.max()); p /= p.sum()
            return (p * np.log(p / ref)).sum()
        h = 1e-6
        fd = np.array([(kl(th + h * e) - kl(th - h * e)) / (2 * h) for e in np.eye(3)])
        via_reward, via_loss = kl_grad_via_reward(th, ref)
        r.close(via_reward, fd, "E[psi k1] equals the gradient of the KL (finite differences)", tol=1e-5)
        r.close(via_loss, [0, 0, 0], "E[grad k1] = E[psi] = 0", tol=1e-8)
    return _run("kl_grad_via_reward", body)


# =====================================================================================
# grpo
# =====================================================================================
def test_verify(verify):
    def body(r):
        cases = [(" 3 + 4 = 7\n#### 7", "7", 1.0, "plain answer"),
                 ("#### 1,200", "1200", 1.0, "thousands comma"),
                 ("#### 7.00", "7", 1.0, "decimal part"),
                 ("#### 25.", "25", 1.0, "trailing period"),
                 ("so -3\n#### -3  ", "-3", 1.0, "negative number, trailing spaces"),
                 ("#### 8", "7", 0.0, "wrong number"),
                 ("The answer is 7", "7", 0.0, "no '####'"),
                 ("#### 7 dollars", "7", 0.0, "does not end in the number"),
                 ("#### 6\n#### 7", "7", 0.0, "two '####': several guesses"),
                 ("#### 7\nQuestion: next", "7", 0.0, "text after the answer"),
                 ("#### 77", "7", 0.0, "77 is not 7")]
        for resp, ans, want, why in cases:
            got = verify(resp, ans)
            r.check(got == want, f"{why}: verify({resp!r}, {ans!r}) should be {want}, got {got!r}")
    return _run("verify", body)


def test_group_advantages(group_advantages):
    def body(r):
        R = torch.tensor([1.0, 0, 0, 0])
        r.close(group_advantages(R, 4, "mean"), [0.75, -0.25, -0.25, -0.25], "mean only")
        r.close(group_advantages(R, 4, "rloo"), [1.0, -1 / 3, -1 / 3, -1 / 3], "RLOO")
        r.close(group_advantages(R, 4, "grpo"), [1.7317, -0.5772, -0.5772, -0.5772], "GRPO", tol=1e-3)
        two = torch.tensor([1.0, 1, 1, 0, 0, 0, 0, 1])
        r.close(group_advantages(two, 4, "mean"), [0.25, 0.25, 0.25, -0.75, -0.25, -0.25, -0.25, 0.75],
                "two groups of 4, each with its own mean")
        r.close(group_advantages(torch.ones(4), 4, "grpo"), [0, 0, 0, 0], "all-same group: zero advantage")
        r.check(tuple(group_advantages(two, 4).shape) == (8,), "should return a flat (B*G,) tensor")
    return _run("group_advantages", body)


def test_grpo_loss(grpo_loss):
    def body(r):
        lp0 = torch.tensor([[-1.0, -2.0, -0.5], [-0.3, -1.5, -9.0]])
        mask = torch.tensor([[1.0, 1, 1], [1, 1, 0]])
        adv = torch.tensor([1.0, -2.0])
        # On-policy, policy = reference: loss = -(sum of A over real tokens) / number of real tokens
        r.close(grpo_loss(lp0, lp0, lp0, adv, mask), -(3 * 1 + 2 * -2) / 5, "on-policy, at the reference")
        lp = lp0.clone().requires_grad_()
        grpo_loss(lp, lp0, lp0, adv, mask).backward()
        r.close(lp.grad, -adv[:, None] * mask / 5, "gradient on-policy: -A / n_tokens (0 on padding)")
        # Clip: ratio 1.5 with A > 0 -> clipped at 1.2, no gradient; ratio 0.5 with A > 0 -> unclipped
        old = torch.zeros(1, 2)
        lp = torch.log(torch.tensor([[1.5, 0.5]])).requires_grad_()
        loss = grpo_loss(lp, old, lp.detach(), torch.tensor([1.0]), torch.ones(1, 2), clip_eps=0.2, beta=0.0)
        r.close(loss, -(1.2 + 0.5) / 2, "clip: ratios (1.5, 0.5), A = +1")
        loss.backward()
        r.close(lp.grad, [[0.0, -0.25]], "clip: no gradient through the clipped token")
        # Negative advantage: ratio 0.5 is clipped at 0.8, ratio 1.5 is not
        lp = torch.log(torch.tensor([[1.5, 0.5]]))
        r.close(grpo_loss(lp, old, lp, torch.tensor([-1.0]), torch.ones(1, 2), beta=0.0), (1.5 + 0.8) / 2,
                "clip with A = -1: ratios (1.5, 0.5)")
        # k3 penalty: policy differs from the reference
        ref = torch.log(torch.tensor([[0.5, 0.3]])); pol = torch.log(torch.tensor([[0.8, 0.1]]))
        k3 = torch.tensor([0.5 / 0.8 - 1 - math.log(0.5 / 0.8), 3.0 - 1 - math.log(3.0)])
        r.close(grpo_loss(pol, pol, ref, torch.tensor([0.0]), torch.ones(1, 2), beta=0.1), 0.1 * k3.mean(),
                "k3 penalty, beta = 0.1, A = 0")
    return _run("grpo_loss", body)
