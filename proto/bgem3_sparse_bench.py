"""Creative Experiment G: BGE-M3 learned contextual sparse lexical head (sparse_linear.pt, 2048 tokens)
screened alone vs TF-IDF and directly next to base_big = [BGE; e5; bgem3_2048; me5l; TF-IDF] on BGE split 0.
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python bgem3_sparse_bench.py [--report]
"""
import argparse
import glob
import json
import pathlib
import time

import numpy as np
import scipy.sparse as sp
import torch

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE
from ideas_x import texts
from joint_screen_bench import eval_block, fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified

OUT = HERE / "results" / "bgem3_sparse_bench.json"
REPO = "BAAI/bge-m3"


class BGEM3SparseExtractor:
    """Extracts BGE-M3's trained contextual sparse lexical weights (250,002-vocab) in 1 forward pass."""

    def __init__(self, device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(REPO)
        self.m = AutoModel.from_pretrained(REPO).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        # Locate sparse_linear.pt inside local HF cache snapshot
        snaps = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--BAAI--bge-m3/snapshots/*/sparse_linear.pt"))
        assert snaps, "sparse_linear.pt not found in local HF cache"
        sd = torch.load(snaps[0], map_location=device, weights_only=True)
        self.w = sd["weight"].float().squeeze(0)  # (1024,)
        self.b = sd["bias"].float().squeeze(0)    # scalar
        self.device = device
        self.vocab_size = self.m.config.vocab_size
        self.special = {self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id, self.tok.unk_token_id}

    @torch.no_grad()
    def extract_csr(self, seq, max_len=2048, budget=8192):
        """Return L2-normalized scipy CSR matrix (n, vocab_size) of max-pooled ReLU sparse token weights."""
        pre = [s[:max_len * 8] for s in seq]
        raw = self.tok(pre, add_special_tokens=True, truncation=True, max_length=max_len, verbose=False)["input_ids"]
        n = len(raw)
        order = sorted(range(n), key=lambda j: -len(raw[j]))
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 1
        rows, cols, vals = [], [], []
        i = 0
        while i < n:
            L = len(raw[order[i]])
            bs = max(1, min(32, budget // max(L, 1)))
            b = order[i:i + bs]
            inp = np.full((len(b), L), pad_id, dtype=np.int64)
            att = np.zeros((len(b), L), dtype=np.int64)
            for r, j in enumerate(b):
                q = raw[j]
                inp[r, :len(q)] = q
                att[r, :len(q)] = 1
            inp_t = torch.from_numpy(inp).to(self.device)
            att_t = torch.from_numpy(att).to(self.device)
            h = self.m(input_ids=inp_t, attention_mask=att_t).last_hidden_state.float()
            tw = torch.relu(h @ self.w + self.b).cpu().numpy()  # (B, L)
            for r, j in enumerate(b):
                q = raw[j]
                acc = {}
                for pos, tid in enumerate(q):
                    if tid in self.special:
                        continue
                    v = float(tw[r, pos])
                    if v > 0.0:
                        if v > acc.get(tid, 0.0):
                            acc[tid] = v
                if acc:
                    nrm = float(np.sqrt(sum(v * v for v in acc.values())))
                    inv = 1.0 / max(nrm, 1e-12)
                    for tid, v in acc.items():
                        rows.append(j)
                        cols.append(tid)
                        vals.append(v * inv)
            i += len(b)
        return sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n, self.vocab_size))


def sparse_kpca(S_tr, S_te, dev):
    """Exact kernel-PCA coordinates of sparse Gram matrix S_tr @ S_tr^T, centred on training rows."""
    G_tr = (S_tr @ S_tr.T).toarray().astype(np.float64)
    G_te = (S_te @ S_tr.T).toarray().astype(np.float64)
    w, V = np.linalg.eigh(G_tr)
    keep = w > 1e-8 * max(float(w[-1]), 1e-12)
    R = V[:, keep] / np.sqrt(w[keep])
    Z_tr = torch.as_tensor(G_tr @ R, dtype=torch.float32, device=dev)
    Z_te = torch.as_tensor(G_te @ R, dtype=torch.float32, device=dev)
    mu = Z_tr.mean(0)
    return Z_tr - mu, Z_te - mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)
    ext = BGEM3SparseExtractor(dev)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = (DIR / "tasks.txt").read_text().split()
    todo = [n for n in names if n not in res]
    t0, last = time.time(), 0.0
    for i, n in enumerate(todo):
        t = ideas.Task(n, 0)
        if t.K < 2:
            continue
        ts, tv, tt = texts(t)
        tr_txt, te_txt = list(ts) + list(tv), list(tt)
        N = len(tr_txt)

        def load_enc(key):
            u = ideas.Task(f"{key}/{n}", 0)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all()
            tr = torch.nn.functional.normalize(torch.cat([u.xs, u.xv]).float().to(dev), dim=1)
            te = torch.nn.functional.normalize(u.xt.float().to(dev), dim=1)
            mu = tr.mean(0)
            return tr - mu, te - mu

        xb = torch.cat([t.xs, t.xv]).float().to(dev)
        xbt = t.xt.float().to(dev)
        mb = xb.mean(0)
        xb, xbt = xb - mb, xbt - mb
        xe, xet = load_enc("e5")
        xm3, xm3t = load_enc("bgem3_2048")
        xml, xmlt = load_enc("me5l")
        zf, zft = tfidf_features(tr_txt, te_txt, dev)

        S = ext.extract_csr(tr_txt + te_txt)
        zs, zst = sparse_kpca(S[:N], S[N:], dev)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        def fit_eval(a_tr, a_te):
            W, r = fit_svd(a_tr, y, t.K, M_mask)
            cv, te = bits(held_out(W[1:], a_tr, folds), y), bits(logits(W[0], a_te), yt)
            j = int(cv.argmin())
            return [float(cv[j]), float(te[j]), j, r]

        # Standalone lexical comparison: TF-IDF vs BGE-M3 sparse vs [TF-IDF; BGE-M3 sparse]
        task_res = {
            "tfidf_alone": fit_eval(zf, zft),
            "sparse_alone": fit_eval(zs, zst),
            "both_lex": fit_eval(torch.cat([zf, zs], 1), torch.cat([zft, zst], 1)),
            "m3_dense_only": fit_eval(xm3, xm3t),
            "m3_dense_sparse": fit_eval(torch.cat([xm3, zs], 1), torch.cat([xm3t, zst], 1)),
        }
        # Main test: added to base_big = [BGE; e5; bgem3_2048; me5l; TF-IDF]
        bb = torch.cat([xb, xe, xm3, xml, zf], 1)
        bbt = torch.cat([xbt, xet, xm3t, xmlt, zft], 1)
        task_res["base_big"] = fit_eval(bb, bbt)
        task_res["sparse_on_big"] = eval_block(bb, bbt, zs, zst, y, yt, t.K, M_mask, folds, task_res["base_big"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n}: "
                  f"tfidf {task_res['tfidf_alone'][1]:.4f}  sp {task_res['sparse_alone'][1]:.4f}  "
                  f"big {task_res['base_big'][1]:.4f}  +sp {task_res['sparse_on_big']['cv'][1]:.4f}  "
                  f"{(last - t0) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {k: r[k][1] for k in ("tfidf_alone", "sparse_alone", "both_lex",
                                         "m3_dense_only", "m3_dense_sparse", "base_big")}
        for sub in ("cv", "b=0.5", "b=1.0"):
            q[f"sp_big:{sub}"] = r["sparse_on_big"][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks: tfidf {np.mean([r['tfidf_alone'] for r in R.values()]):.4f}, "
          f"m3_sparse {np.mean([r['sparse_alone'] for r in R.values()]):.4f}, "
          f"both_lex {np.mean([r['both_lex'] for r in R.values()]):.4f}, "
          f"m3_dense {np.mean([r['m3_dense_only'] for r in R.values()]):.4f}, "
          f"m3_dense+sp {np.mean([r['m3_dense_sparse'] for r in R.values()]):.4f}, "
          f"base_big {np.mean([r['base_big'] for r in R.values()]):.4f}")
    for a, b in (("sparse_alone", "tfidf_alone"), ("both_lex", "tfidf_alone"),
                 ("m3_dense_sparse", "m3_dense_only"),
                 ("sp_big:cv", "base_big"), ("sp_big:b=0.5", "base_big"), ("sp_big:b=1.0", "base_big")):
        line(f"  {a} − {b}", paired(R, a, b))
        line("    without Diversity", paired(R, a, b, no))


if __name__ == "__main__":
    main()
