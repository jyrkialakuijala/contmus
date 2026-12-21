"""Fixed GPT-2-medium (712 surprise, 715 fill-in-the-blank) + sentence second moments / covariance
(pairs_diag follow-up) vs document quadratic control, screened directly next to [BGE; e5; TF-IDF].
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python gpt2_cov_bench.py [--tasks A,B] [--report]
"""
import argparse
import json
import time

import numpy as np
import torch

import ideas
from added_family import family, line, paired
from embed_units import embed_units
from embed_windows import DIR, HERE, TEXTS, Encoder
from ideas_x import split_index, texts
from joint_screen_bench import eval_block, fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified
from text_units import paragraphs, sentences

OUT = HERE / "results" / "gpt2_cov_bench.json"
PCA_R = 32


def center_then_unit(H_np, N, dev):
    """Center using training rows [:N] FIRST, then row-normalize to unit length (handles GPT-2's constant spike)."""
    H = torch.as_tensor(H_np, dtype=torch.float32, device=dev)
    mu = H[:N].mean(0, keepdim=True)
    Hc = H - mu
    n = torch.linalg.norm(Hc, dim=1, keepdim=True)
    Hn = torch.where(n > 1e-6, Hc / n.clamp(min=1e-12), torch.zeros_like(Hc))
    # Re-center slightly after normalization (using train rows only)
    m2 = Hn[:N].mean(0, keepdim=True)
    return Hn[:N] - m2, Hn[N:] - m2


def unit_then_center(M_np, N, dev):
    M = torch.as_tensor(M_np, dtype=torch.float32, device=dev)
    n = torch.linalg.norm(M, dim=1, keepdim=True)
    Mn = torch.where(n > 1e-6, M / n.clamp(min=1e-12), torch.zeros_like(M))
    mu = Mn[:N].mean(0, keepdim=True)
    return Mn[:N] - mu, Mn[N:] - mu


class GPT2Fixed:
    """Uses openai-community/gpt2 tokenizer (50,257 BPE vocab) + openai-community/gpt2-medium weights.
    Returns RAW (un-normalized) hidden states so center_then_unit removes the constant spike cleanly."""

    def __init__(self, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
        self.tok.pad_token = self.tok.eos_token
        assert self.tok.vocab_size == 50257, self.tok.vocab_size
        self.m = AutoModelForCausalLM.from_pretrained("openai-community/gpt2-medium").to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        self.device = device
        self.suffix_ids = self.tok.encode("\nThis text is about", add_special_tokens=False)

    @torch.no_grad()
    def extract(self, all_texts, max_text_toks=496, budget=2048):
        raw_ids = self.tok(all_texts, add_special_tokens=False, verbose=False)["input_ids"]
        seqs, text_lens = [], []
        for ids in raw_ids:
            t_ids = ids[:max_text_toks] if ids else [self.tok.eos_token_id]
            text_lens.append(len(t_ids))
            seqs.append(t_ids + self.suffix_ids)

        n, d = len(seqs), self.m.config.n_embd
        mean_h = np.zeros((n, d), np.float32)
        surp_h = np.zeros((n, d), np.float32)
        fitb_h = np.zeros((n, d), np.float32)

        order = sorted(range(n), key=lambda j: -len(seqs[j]))
        i, pad_id = 0, self.tok.pad_token_id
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
            h = out.hidden_states[-1].float()
            logits_lm = out.logits[:, :-1].float()
            nll = torch.nn.functional.cross_entropy(
                logits_lm.reshape(-1, logits_lm.size(-1)),
                inp[:, 1:].reshape(-1),
                reduction="none",
            ).view(len(b), L - 1)
            for r, j in enumerate(b):
                tl, tot_l = text_lens[j], len(seqs[j])
                ht = h[r, :tl]
                mean_h[j] = ht.mean(0).cpu().numpy()
                if tl >= 2:
                    s = nll[r, :tl - 1]
                    w = torch.cat([s.mean().unsqueeze(0), s])
                    surp_h[j] = ((w[:, None] * ht).sum(0) / w.sum().clamp(min=1e-6)).cpu().numpy()
                else:
                    surp_h[j] = mean_h[j]
                fitb_h[j] = h[r, tot_l - 1].cpu().numpy()
            i += len(b)
        return mean_h, surp_h, fitb_h


def doc_quad_features(X_np, N, r=PCA_R):
    """Upper triangle of z_doc z_doc^T on top-r training PCA axes of BGE (528-d)."""
    mu = X_np[:N].mean(0, keepdims=True)
    Xc = X_np - mu
    C = (Xc[:N].T @ Xc[:N]) / max(N, 1)
    eig, V = np.linalg.eigh(C.astype(np.float64))
    idx = np.argsort(eig)[::-1][:r]
    Vr = V[:, idx].astype(np.float32)
    sr = np.sqrt(np.maximum(eig[idx], 1e-6)).astype(np.float32)
    Z = (Xc @ Vr) / sr[None, :]
    tri = np.triu_indices(r, 0)
    Q = (Z[:, :, None] * Z[:, None, :])[:, tri[0], tri[1]]
    return Q.astype(np.float32)


def sent_second_moments(E_np, counts, N, r=PCA_R):
    """Return (sent_m2, sent_cov): (1/m) Σ z_i z_i^T and (1/m) Σ (z_i - z̄)(z_i - z̄)^T in top-r sentence PCA."""
    n_all = len(counts)
    offsets = np.zeros(n_all + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    m_tr = int(offsets[N])
    mu = E_np[:m_tr].mean(0, keepdims=True)
    Ec = E_np - mu
    C = (Ec[:m_tr].T @ Ec[:m_tr]) / max(m_tr, 1)
    eig, V = np.linalg.eigh(C.astype(np.float64))
    idx = np.argsort(eig)[::-1][:r]
    Vr = V[:, idx].astype(np.float32)
    sr = np.sqrt(np.maximum(eig[idx], 1e-6)).astype(np.float32)
    Z = (Ec @ Vr) / sr[None, :]
    tri = np.triu_indices(r, 0)
    m2 = np.zeros((n_all, len(tri[0])), np.float32)
    cov = np.zeros((n_all, len(tri[0])), np.float32)
    for i in range(n_all):
        a, b = int(offsets[i]), int(offsets[i + 1])
        m = b - a
        zi = Z[a:b]
        m2[i] = ((zi.T @ zi) / max(m, 1))[tri]
        if m >= 2:
            zc = zi - zi.mean(0, keepdims=True)
            cov[i] = ((zc.T @ zc) / m)[tri]
    return m2, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    enc = Encoder(dev)
    torch.cuda.set_per_process_memory_fraction(10e9 / torch.cuda.get_device_properties(0).total_memory)
    gpt2 = GPT2Fixed(dev)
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
        tr_txt, te_txt = list(ts) + list(tv), list(tt)
        all_t = tr_txt + te_txt
        N = len(tr_txt)

        # Base_j = [BGE; e5; TF-IDF]
        xb_raw = torch.cat([t.xs, t.xv, t.xt]).float()
        xb = xb_raw[:N].to(dev)
        xbt = xb_raw[N:].to(dev)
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

        W0, r0 = fit_svd(bx, y, t.K, M)
        cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
        j0 = int(cv0.argmin())
        task_res = {"base_j": [float(cv0[j0]), float(te0[j0]), j0, r0]}

        # GPT-2-medium (center-then-unit)
        gm, gs, gf = gpt2.extract(all_t)
        for k, raw in (("gpt2_mean", gm), ("gpt2_surp", gs), ("gpt2_fitb", gf)):
            z, zt = center_then_unit(raw, N, dev)
            task_res[k] = eval_block(bx, bxt, z, zt, y, yt, t.K, M, folds, task_res["base_j"])

        # Document quadratic control
        dq = doc_quad_features(xb_raw.numpy(), N)
        z, zt = unit_then_center(dq, N, dev)
        task_res["doc_quad"] = eval_block(bx, bxt, z, zt, y, yt, t.K, M, folds, task_res["base_j"])

        # Sentence second moments & covariance (72 multi-sentence tasks, without arXiv)
        if (DIR / "bge_units" / f"{n}.npz").exists() and n != "ArxivClassification.v2":
            d = json.load(open(TEXTS / f"{n}.json"))
            tr_i, va_i, te_i = split_index(t)
            order = np.concatenate([tr_i, va_i, te_i])
            T = d["tr"] + d["te"]
            S = [[s for p in paragraphs(T[r]) for s in sentences(p)] for r in order]
            counts = np.array([len(q) for q in S], dtype=np.int64)
            uniq = {}
            ix = [uniq.setdefault(s, len(uniq)) for q in S for s in q]
            E_np = embed_units(enc, list(uniq))[ix]
            m2, cov = sent_second_moments(E_np, counts, N)
            for k, arr in (("sent_m2", m2), ("sent_cov", cov)):
                z, zt = unit_then_center(arr, N, dev)
                task_res[k] = eval_block(bx, bxt, z, zt, y, yt, t.K, M, folds, task_res["base_j"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            sm = f" m2 {task_res['sent_m2']['cv'][1]:.4f}" if "sent_m2" in task_res else ""
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n} (N={N}, K={t.K}): "
                  f"base_j {task_res['base_j'][1]:.4f}  g_m {task_res['gpt2_mean']['cv'][1]:.4f}  "
                  f"g_s {task_res['gpt2_surp']['cv'][1]:.4f}  g_f {task_res['gpt2_fitb']['cv'][1]:.4f}  "
                  f"dq {task_res['doc_quad']['cv'][1]:.4f}{sm}  "
                  f"{(last - t0) / 60:.1f} min, left {(last - t0) / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
                  flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base_j": r["base_j"][1]}
        for k in ("gpt2_mean", "gpt2_surp", "gpt2_fitb", "doc_quad", "sent_m2", "sent_cov"):
            if k in r:
                for sub in ("cv", "b=0.5", "b=1.0"):
                    q[f"{k}:{sub}"] = r[k][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks, base_j [BGE; e5; TF-IDF] LR {np.mean([r['base_j'] for r in R.values()]):.4f} bits")
    for k in ("gpt2_mean", "gpt2_surp", "gpt2_fitb", "doc_quad", "sent_m2", "sent_cov"):
        Q = {t: r for t, r in R.items() if f"{k}:cv" in r}
        print(f"\n--- {k} ({len(Q)} tasks) ---")
        for sub in ("cv", "b=0.5", "b=1.0"):
            line(f"  {k}:{sub} − base_j", paired(Q, f"{k}:{sub}", "base_j"))
            line("    without Diversity", paired(Q, f"{k}:{sub}", "base_j", no))
    print("\n--- Paired vs Controls (CV) ---")
    for a, b in (("gpt2_surp:cv", "gpt2_mean:cv"), ("gpt2_fitb:cv", "gpt2_mean:cv"),
                 ("sent_m2:cv", "doc_quad:cv"), ("sent_cov:cv", "doc_quad:cv")):
        Q = {t: r for t, r in R.items() if a in r and b in r}
        line(f"  {a} − {b}", paired(Q, a, b))
        line("    without Diversity", paired(Q, a, b, no))


if __name__ == "__main__":
    main()
