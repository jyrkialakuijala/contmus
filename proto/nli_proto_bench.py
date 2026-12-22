"""Creative Experiment B: Nyström Cross-Encoder Entailment Space (nli_proto) vs single-text DeBERTa
and bi-encoder prototype controls, screened directly next to [BGE; e5; TF-IDF] on BGE split 0.
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python nli_proto_bench.py [--tasks A,B] [--report]
"""
import argparse
import json
import time

import numpy as np
import torch

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE
from ideas_x import texts
from gpt2_cov_bench import center_then_unit
from joint_screen_bench import eval_block, fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified

OUT = HERE / "results" / "nli_proto_bench.json"
MODEL = "cross-encoder/nli-deberta-v3-small"
M_ANCHORS = 24
MAX_SIDE = 120


def select_anchors(X_tr, m=M_ANCHORS):
    """Unsupervised deterministic farthest-point (k-center) anchor selection on training BGE rows."""
    n = len(X_tr)
    m = min(m, n)
    # Start from the row closest to the training centroid
    c = X_tr.mean(0)
    c /= max(np.linalg.norm(c), 1e-12)
    first = int(np.argmax(X_tr @ c))
    chosen = [first]
    # Cosine distance to nearest chosen anchor
    min_d = 1.0 - (X_tr @ X_tr[first])
    for _ in range(1, m):
        min_d[chosen[-1]] = -1.0
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        d = 1.0 - (X_tr @ X_tr[nxt])
        min_d = np.minimum(min_d, d)
    return np.array(chosen, dtype=np.int64)


class NLIProtoExtractor:
    def __init__(self, device="cuda"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.m = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        self.device = device
        self.cls_id = self.tok.cls_token_id
        self.sep_id = self.tok.sep_token_id
        self.pad_id = self.tok.pad_token_id

    @torch.no_grad()
    def single_cls(self, ids_list, budget=24576):
        """Control: single-text mean-pooled last hidden state (768-d, raw un-normalized)."""
        n = len(ids_list)
        seqs = [[self.cls_id] + q[:250] + [self.sep_id] for q in ids_list]
        order = sorted(range(n), key=lambda j: -len(seqs[j]))
        out = np.zeros((n, self.m.config.hidden_size), np.float32)
        i = 0
        while i < n:
            L = len(seqs[order[i]])
            bs = max(1, min(256, budget // max(L, 1)))
            b = order[i:i + bs]
            inp = torch.full((len(b), L), self.pad_id, dtype=torch.long, device=self.device)
            att = torch.zeros((len(b), L), dtype=torch.long, device=self.device)
            for r, j in enumerate(b):
                q = seqs[j]
                inp[r, :len(q)] = torch.tensor(q, dtype=torch.long, device=self.device)
                att[r, :len(q)] = 1
            h = self.m.deberta(input_ids=inp, attention_mask=att).last_hidden_state.float()
            mask = att[..., None].float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            out[b] = pooled.cpu().numpy()
            i += len(b)
        return out

    @torch.no_grad()
    def pair_logits(self, ids_all, anchor_idx, budget=32768):
        """Score every (text_i, anchor_m) pair with cross-encoder NLI -> (n, M, 3) float32 logits."""
        n, M = len(ids_all), len(anchor_idx)
        p_ids = [q[:MAX_SIDE] for q in ids_all]
        h_ids = [p_ids[a] for a in anchor_idx]

        # Build index list (i, m) sorted by total sequence length for minimal padding
        pairs = [(i, m, len(p_ids[i]) + len(h_ids[m]) + 3) for i in range(n) for m in range(M)]
        pairs.sort(key=lambda x: -x[2])

        out = np.zeros((n, M, 3), np.float32)
        idx = 0
        tot = len(pairs)
        while idx < tot:
            L = pairs[idx][2]
            bs = max(1, min(512, budget // max(L, 1)))
            batch = pairs[idx:idx + bs]
            B = len(batch)
            inp = np.full((B, L), self.pad_id, dtype=np.int64)
            att = np.zeros((B, L), dtype=np.int64)
            tti = np.zeros((B, L), dtype=np.int64)
            for r, (i_row, m_col, _) in enumerate(batch):
                pi, hm = p_ids[i_row], h_ids[m_col]
                lp, lh = len(pi), len(hm)
                inp[r, 0] = self.cls_id
                inp[r, 1:1 + lp] = pi
                inp[r, 1 + lp] = self.sep_id
                inp[r, 2 + lp:2 + lp + lh] = hm
                inp[r, 2 + lp + lh] = self.sep_id
                att[r, :3 + lp + lh] = 1
                tti[r, 2 + lp:3 + lp + lh] = 1
            inp_t = torch.from_numpy(inp).to(self.device)
            att_t = torch.from_numpy(att).to(self.device)
            tti_t = torch.from_numpy(tti).to(self.device)
            lg = self.m(input_ids=inp_t, attention_mask=att_t, token_type_ids=tti_t).logits.float().cpu().numpy()
            for r, (i_row, m_col, _) in enumerate(batch):
                out[i_row, m_col] = lg[r]
            idx += B
        return out


def impute_and_scale(F_np, anchor_idx, N, dev):
    """Impute self-entries (row == anchor_idx[m]) with non-self training median,
    standardize per column on training rows, row-normalize to unit length, and center."""
    F = F_np.copy()  # (n_all, M, C)
    n_all, M, C = F.shape
    tr_mask = np.ones(N, dtype=bool)
    for m, a in enumerate(anchor_idx):
        tr_mask[a] = False
        med = np.median(F[:N][tr_mask, m], axis=0)
        F[a, m] = med
        tr_mask[a] = True
    X = F.reshape(n_all, M * C)
    mu = X[:N].mean(0, keepdims=True)
    sd = np.maximum(X[:N].std(0, keepdims=True), 1e-4)
    Xs = (X - mu) / sd
    Xt = torch.as_tensor(Xs, dtype=torch.float32, device=dev)
    nrm = torch.linalg.norm(Xt, dim=1, keepdim=True)
    Xn = torch.where(nrm > 1e-6, Xt / nrm.clamp(min=1e-12), torch.zeros_like(Xt))
    m2 = Xn[:N].mean(0, keepdim=True)
    return Xn[:N] - m2, Xn[N:] - m2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(12e9 / torch.cuda.get_device_properties(0).total_memory)
    ext = NLIProtoExtractor(dev)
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
        xe_raw = torch.nn.functional.normalize(torch.cat([u.xs, u.xv, u.xt]).float(), dim=1)
        xb, xbt = xb_raw[:N].to(dev), xb_raw[N:].to(dev)
        xe, xet = xe_raw[:N].to(dev), xe_raw[N:].to(dev)
        mb, me = xb.mean(0), xe.mean(0)
        xb, xbt = xb - mb, xbt - mb
        xe, xet = xe - me, xet - me
        zf, zft = tfidf_features(tr_txt, te_txt, dev)
        bx = torch.cat([xb, xe, zf], 1)
        bxt = torch.cat([xbt, xet, zft], 1)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        W0, r0 = fit_svd(bx, y, t.K, M_mask)
        cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
        j0 = int(cv0.argmin())
        task_res = {"base_j": [float(cv0[j0]), float(te0[j0]), j0, r0]}

        # Pre-truncate strings to 1400 chars before tokenizing (keeps ArXiv/Patent fast)
        short_t = [s[:1400] for s in all_t]
        ids_all = ext.tok(short_t, add_special_tokens=False, verbose=False)["input_ids"]

        # Unsupervised farthest-point anchors on training BGE rows
        xb_np = xb_raw.numpy()
        xe_np = xe_raw.numpy()
        anchors = select_anchors(xb_np[:N], M_ANCHORS)

        # Cross-encoder NLI logits and softmax probs
        nli_lg = ext.pair_logits(ids_all, anchors)  # (n_all, M, 3)
        lg_s = nli_lg - nli_lg.max(axis=2, keepdims=True)
        nli_pr = np.exp(lg_s)
        nli_pr /= nli_pr.sum(axis=2, keepdims=True)

        # Control 1: single-text DeBERTa-v3 hidden state
        deb_raw = ext.single_cls(ids_all)

        # Control 2: bi-encoder prototype cosines on the exact same anchors
        bge_sim = xb_np @ xb_np[anchors].T
        e5_sim = xe_np @ xe_np[anchors].T
        bi_proto = np.stack([bge_sim, e5_sim], axis=2)  # (n_all, M, 2)

        for k, pair_t in (
            ("nli_logit", impute_and_scale(nli_lg, anchors, N, dev)),
            ("nli_prob", impute_and_scale(nli_pr, anchors, N, dev)),
            ("deberta_cls", center_then_unit(deb_raw, N, dev)),
            ("bge_proto", impute_and_scale(bi_proto, anchors, N, dev)),
        ):
            z, zt = pair_t
            task_res[k] = eval_block(bx, bxt, z, zt, y, yt, t.K, M_mask, folds, task_res["base_j"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n} (N={N}, K={t.K}): "
                  f"base_j {task_res['base_j'][1]:.4f}  nli_lg {task_res['nli_logit']['cv'][1]:.4f}  "
                  f"nli_pr {task_res['nli_prob']['cv'][1]:.4f}  deb {task_res['deberta_cls']['cv'][1]:.4f}  "
                  f"bi_p {task_res['bge_proto']['cv'][1]:.4f}  "
                  f"{(last - t0) / 60:.1f} min, left {(last - t0) / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
                  flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base_j": r["base_j"][1]}
        for k in ("nli_logit", "nli_prob", "deberta_cls", "bge_proto"):
            for sub in ("cv", "b=0.5", "b=1.0"):
                q[f"{k}:{sub}"] = r[k][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks, base_j [BGE; e5; TF-IDF] LR {np.mean([r['base_j'] for r in R.values()]):.4f} bits")
    for k in ("nli_logit", "nli_prob", "deberta_cls", "bge_proto"):
        print(f"\n--- {k} ---")
        for sub in ("cv", "b=0.5", "b=1.0"):
            line(f"  {k}:{sub} − base_j", paired(R, f"{k}:{sub}", "base_j"))
            line("    without Diversity", paired(R, f"{k}:{sub}", "base_j", no))
    print("\n--- Paired vs Controls (CV) ---")
    for a, b in (("nli_logit:cv", "deberta_cls:cv"), ("nli_logit:cv", "bge_proto:cv"),
                 ("nli_prob:cv", "deberta_cls:cv"), ("nli_prob:cv", "bge_proto:cv")):
        line(f"  {a} − {b}", paired(R, a, b))
        line("    without Diversity", paired(R, a, b, no))


if __name__ == "__main__":
    main()
