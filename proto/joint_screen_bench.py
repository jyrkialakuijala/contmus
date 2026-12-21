"""Screen shuf (708), anon (707 control), and GPT-2-medium (712 surprise, 715 fill-in-the-blank)
directly next to [BGE; e5; TF-IDF] on the 99 development tasks (split 0).
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python joint_screen_bench.py [--tasks A,B] [--report]
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE, Encoder
from ideas_x import texts
from prior_bench import LAMBDAS, bits, held_out, logits
from sentence_weights import stratified
from text_perturb_bench import debruijn_pair, encode_texts, unit_or_zero, word_shuffles

BETAS = (0.0, 0.25, 0.5, 1.0)
OUT = HERE / "results" / "joint_screen_bench.json"
CHAR = dict(analyzer="char_wb", ngram_range=(3, 5))
WORD = dict(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")


def fit_svd(x, y, K, masks, steps=200):
    """Exact ridge LR via thin SVD (fast when d > N): W = V @ W_r, same solution as prior_bench.fit."""
    N = len(x)
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    e = (S * S) / N
    keep = e > 1e-10 * e[0].clamp(min=1e-12)
    V = Vh[keep].T
    e = e[keep]
    z = torch.cat([U[:, keep] * S[keep], torch.ones(N, 1, device=x.device, dtype=x.dtype)], 1)
    e = torch.cat([e, torch.ones(1, device=x.device, dtype=x.dtype)])
    lam = torch.tensor(LAMBDAS, dtype=x.dtype, device=x.device)
    L, F = len(lam), len(masks)
    grow = (N / masks.sum(1)).repeat_interleave(L)[:, None]
    M = (masks / masks.sum(1, keepdim=True)).repeat_interleave(L, 0)
    on = torch.ones(len(e), device=x.device, dtype=x.dtype)
    on[-1] = 0
    reg = lam.repeat(F)[:, None] * on
    P = 1 / (0.5 * e * grow + reg + 1e-9)
    Y = torch.nn.functional.one_hot(y, K).to(x.dtype)
    W = torch.zeros(F * L, z.shape[1], K, device=x.device, dtype=x.dtype)
    Q, t = W.clone(), torch.ones(F * L, device=x.device, dtype=x.dtype)
    grad = lambda W: z.T @ ((torch.softmax(z @ W, -1) - Y) * M[:, :, None]) + reg[:, :, None] * W
    for _ in range(steps):
        G = grad(Q)
        Nn = Q - P[:, :, None] * G
        t = torch.where((G * (Nn - W)).sum((1, 2)) > 0, torch.ones_like(t), t)
        t2 = (1 + torch.sqrt(1 + 4 * t * t)) / 2
        Q = Nn + ((t - 1) / t2)[:, None, None] * (Nn - W)
        W, t = Nn, t2
    res = float((P[:, :, None] * grad(W) ** 2).sum((1, 2)).max())
    W_full = torch.cat([V @ W[:, :-1], W[:, -1:]], 1)
    return W_full.view(F, L, -1, K), res


def tfidf_features(tr_txt, te_txt, dev):
    """Kernel-PCA coordinates of mean(char 3-5, word 1-2) TF-IDF Gram matrix, fitted on tr_txt only."""
    G_tr, G_te = 0.0, 0.0
    for kw in (CHAR, WORD):
        for min_df in (2, 1):
            try:
                v = TfidfVectorizer(sublinear_tf=True, min_df=min_df, max_features=200_000, **kw).fit(tr_txt)
                break
            except ValueError:
                if min_df == 1:
                    raise
        M, E = v.transform(tr_txt), v.transform(te_txt)
        G_tr = G_tr + 0.5 * (M @ M.T).toarray()
        G_te = G_te + 0.5 * (E @ M.T).toarray()
    w, V = np.linalg.eigh(G_tr)
    keep = w > 1e-8 * w[-1]
    R = V[:, keep] / np.sqrt(w[keep])
    Z_tr = torch.as_tensor(G_tr @ R, dtype=torch.float32, device=dev)
    Z_te = torch.as_tensor(G_te @ R, dtype=torch.float32, device=dev)
    mu = Z_tr.mean(0)
    return Z_tr - mu, Z_te - mu


class GPT2Extractor:
    """Single-pass extractor for gpt2-medium: mean hidden state, surprisal-weighted hidden state (712),
    and fill-in-the-blank last hidden state after '\\nThis text is about' (715)."""

    def __init__(self, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = "openai-community/gpt2-medium"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        self.device = device
        self.suffix_ids = self.tok.encode("\nThis text is about", add_special_tokens=False)

    @torch.no_grad()
    def extract(self, all_texts, max_text_toks=496, budget=2048):
        """Returns (mean_h, surp_h, fitb_h), each (n, 1024) unit-normalized float32."""
        raw_ids = self.tok(all_texts, add_special_tokens=False, verbose=False)["input_ids"]
        seqs = []
        text_lens = []
        for ids in raw_ids:
            t_ids = ids[:max_text_toks] if ids else [self.tok.eos_token_id]
            text_lens.append(len(t_ids))
            seqs.append(t_ids + self.suffix_ids)

        n = len(seqs)
        d = self.m.config.n_embd
        mean_h = np.zeros((n, d), np.float32)
        surp_h = np.zeros((n, d), np.float32)
        fitb_h = np.zeros((n, d), np.float32)

        order = sorted(range(n), key=lambda j: -len(seqs[j]))
        i = 0
        pad_id = self.tok.pad_token_id
        while i < n:
            L = len(seqs[order[i]])
            bs = max(1, min(32, budget // max(L, 1)))
            b = order[i:i + bs]
            inp = torch.full((len(b), L), pad_id, dtype=torch.long, device=self.device)
            att = torch.zeros((len(b), L), dtype=torch.long, device=self.device)
            for r, j in enumerate(b):
                q = seqs[j]
                inp[r, :len(q)] = torch.tensor(q, dtype=torch.long, device=self.device)
                att[r, :len(q)] = 1
            out = self.m(input_ids=inp, attention_mask=att, output_hidden_states=True)
            h = out.hidden_states[-1].float()       # (B, L, d)
            logits_lm = out.logits[:, :-1].float()  # (B, L-1, V)
            # Per-token NLL (surprisal) for positions 1..L-1
            nll = torch.nn.functional.cross_entropy(
                logits_lm.reshape(-1, logits_lm.size(-1)),
                inp[:, 1:].reshape(-1),
                reduction="none",
            ).view(len(b), L - 1)
            for r, j in enumerate(b):
                tl = text_lens[j]
                tot_l = len(seqs[j])
                ht = h[r, :tl]
                mean_h[j] = ht.mean(0).cpu().numpy()
                if tl >= 2:
                    # Position 0 has no prior context; give it the mean surprisal of positions 1..tl-1
                    s = nll[r, :tl - 1]
                    w = torch.cat([s.mean().unsqueeze(0), s])
                    surp_h[j] = ((w[:, None] * ht).sum(0) / w.sum().clamp(min=1e-6)).cpu().numpy()
                else:
                    surp_h[j] = mean_h[j]
                fitb_h[j] = h[r, tot_l - 1].cpu().numpy()
            i += len(b)
        return unit_or_zero(mean_h), unit_or_zero(surp_h), unit_or_zero(fitb_h)


def eval_block(bx, bxt, z, zt, y, yt, K, M, folds, base_res):
    out = {}
    best_cv, best_te, best_b, max_r = base_res[0], base_res[1], 0.0, base_res[3]
    for b in BETAS[1:]:
        a, at = torch.cat([bx, b * z], 1), torch.cat([bxt, b * zt], 1)
        W, r = fit_svd(a, y, K, M)
        max_r = max(max_r, r)
        cv, te = bits(held_out(W[1:], a, folds), y), bits(logits(W[0], at), yt)
        j = int(cv.argmin())
        out[f"b={b}"] = [float(cv[j]), float(te[j]), j, r]
        if float(cv[j]) < best_cv:
            best_cv, best_te, best_b = float(cv[j]), float(te[j]), b
    out["cv"] = [best_cv, best_te, best_b, max_r]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    enc = Encoder(dev)
    # Increase cap to 6 GB (RTX 5090 has 32 GB) so BGE + gpt2-medium + SVD fits comfortably
    torch.cuda.set_per_process_memory_fraction(6e9 / torch.cuda.get_device_properties(0).total_memory)
    gpt2 = GPT2Extractor(dev)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()
    todo = [n for n in names if n not in res]
    t0, last = time.time(), 0.0
    for i, n in enumerate(todo):
        t = ideas.Task(n, 0)
        if t.K < 2:
            continue
        u = ideas.Task(f"e5/{n}", 0)
        assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
        ts, tv, tt = texts(t)
        tr_txt = list(ts) + list(tv)
        te_txt = list(tt)
        all_t = tr_txt + te_txt
        N = len(tr_txt)

        # Base_j = [BGE; e5; TF-IDF]
        xb = torch.cat([t.xs, t.xv]).float().to(dev)
        xbt = t.xt.float().to(dev)
        xe = torch.nn.functional.normalize(torch.cat([u.xs, u.xv]).float().to(dev), dim=1)
        xet = torch.nn.functional.normalize(u.xt.float().to(dev), dim=1)
        mb, me = xb.mean(0), xe.mean(0)
        xb, xbt = xb - mb, xbt - mb
        xe, xet = xe - me, xet - me
        zf, zft = tfidf_features(tr_txt, te_txt, dev)
        bx = torch.cat([xb, xe, zf], 1)
        bxt = torch.cat([xbt, xet, zft], 1)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        # Candidate blocks
        M_n = len(all_t)
        _, anon_t = zip(*(debruijn_pair(s) for s in all_t))
        sh_t = [s for txt in all_t for s in word_shuffles(txt)]
        E_bge = encode_texts(enc, [*anon_t, *sh_t])
        e_anon = E_bge[:M_n]
        e_shuf = unit_or_zero(E_bge[M_n:].reshape(M_n, 3, 768).mean(1))
        g_mean, g_surp, g_fitb = gpt2.extract(all_t)

        blocks = {
            "shuf": e_shuf,
            "anon": e_anon,
            "gpt2_mean": g_mean,
            "gpt2_surp": g_surp,
            "gpt2_fitb": g_fitb,
        }

        W0, r0 = fit_svd(bx, y, t.K, M)
        cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
        j0 = int(cv0.argmin())
        task_res = {"base_j": [float(cv0[j0]), float(te0[j0]), j0, r0]}

        for k, Z in blocks.items():
            Zt = torch.as_tensor(Z, dtype=torch.float32, device=dev)
            z, zt = Zt[:N], Zt[N:]
            zm = z.mean(0)
            task_res[k] = eval_block(bx, bxt, z - zm, zt - zm, y, yt, t.K, M, folds, task_res["base_j"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n} (N={N}, K={t.K}): "
                  f"base_j {task_res['base_j'][1]:.4f}  shuf {task_res['shuf']['cv'][1]:.4f}  "
                  f"anon {task_res['anon']['cv'][1]:.4f}  g_mean {task_res['gpt2_mean']['cv'][1]:.4f}  "
                  f"g_surp {task_res['gpt2_surp']['cv'][1]:.4f}  g_fitb {task_res['gpt2_fitb']['cv'][1]:.4f}  "
                  f"{(last - t0) / 60:.1f} min, left {(last - t0) / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
                  flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    max_r = 0.0
    for n, r in res.items():
        q = R[n] = {"base_j": r["base_j"][1]}
        max_r = max(max_r, r["base_j"][3])
        for k in ("shuf", "anon", "gpt2_mean", "gpt2_surp", "gpt2_fitb"):
            for sub in ("cv", "b=0.5", "b=1.0"):
                q[f"{k}:{sub}"] = r[k][sub][1]
                max_r = max(max_r, r[k][sub][3])
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks, base_j [BGE; e5; TF-IDF] LR {np.mean([r['base_j'] for r in R.values()]):.4f} bits, "
          f"max residual {max_r:.1e}")
    for k in ("shuf", "anon", "gpt2_mean", "gpt2_surp", "gpt2_fitb"):
        print(f"\n--- {k} ---")
        for sub in ("cv", "b=0.5", "b=1.0"):
            line(f"  {k}:{sub} − base_j", paired(R, f"{k}:{sub}", "base_j"))
            line("    without Diversity", paired(R, f"{k}:{sub}", "base_j", no))
    print("\n--- GPT-2 controls (CV) ---")
    for a, b in (("gpt2_surp:cv", "gpt2_mean:cv"), ("gpt2_fitb:cv", "gpt2_mean:cv")):
        line(f"  {a} − {b}", paired(R, a, b))
        line("    without Diversity", paired(R, a, b, no))


if __name__ == "__main__":
    main()
