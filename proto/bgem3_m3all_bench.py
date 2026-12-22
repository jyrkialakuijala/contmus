"""Creative Experiment H: Zero-extra-pass internal signals from BAAI/bge-m3 (24 layers, 2048 tokens):
  m3_L16, m3_L12  middle-layer mean pooling (center-then-unit)
  m3_max          layer-24 token-level max pooling (center-then-unit)
  m3_colbert      Idea 410: sparse-pruned top-32 ColBERT MaxSim (colbert_linear.pt) kernel features

Screened against base_m3 (bgem3_2048 alone) AND base_ultra ([BGE; e5; bgem3_2048; me5l; 0.5*me5l_L16; TF-IDF]).
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python bgem3_m3all_bench.py [--report]
"""
import argparse
import glob
import json
import pathlib
import time

import numpy as np
import torch

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE
from gpt2_cov_bench import center_then_unit
from ideas_x import texts
from joint_screen_bench import eval_block, fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified

OUT = HERE / "results" / "bgem3_m3all_bench.json"
REPO = "BAAI/bge-m3"
TOP_K = 32


class BGEM3AllExtractor:
    def __init__(self, device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(REPO)
        self.m = AutoModel.from_pretrained(REPO).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        snap = pathlib.Path(glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--BAAI--bge-m3/snapshots/*/sparse_linear.pt"))[0]).parent
        sp_sd = torch.load(snap / "sparse_linear.pt", map_location=device, weights_only=True)
        cb_sd = torch.load(snap / "colbert_linear.pt", map_location=device, weights_only=True)
        self.sp_w = sp_sd["weight"].float().squeeze(0)  # (1024,)
        self.sp_b = sp_sd["bias"].float().squeeze(0)
        self.cb_w = cb_sd["weight"].float()             # (1024, 1024)
        self.cb_b = cb_sd["bias"].float()               # (1024,)
        self.device = device
        self.dim = self.m.config.hidden_size
        self.special = torch.tensor(
            [t for t in (self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id, self.tok.unk_token_id) if t is not None],
            dtype=torch.long, device=device,
        )

    @torch.no_grad()
    def extract(self, seq, max_len=2048, budget=8192):
        """One forward pass -> raw (L12, L16, max24) numpy (n, 1024), plus ColBERT tensors
        C (n, TOP_K, 1024) fp16 on GPU and mask M (n, TOP_K) float32 on GPU."""
        pre = [s[:max_len * 8] for s in seq]
        raw = self.tok(pre, add_special_tokens=True, truncation=True, max_length=max_len, verbose=False)["input_ids"]
        n, d = len(raw), self.dim
        l12 = np.zeros((n, d), np.float32)
        l16 = np.zeros((n, d), np.float32)
        mx = np.zeros((n, d), np.float32)
        C = torch.zeros((n, TOP_K, d), dtype=torch.float16, device=self.device)
        C_mask = torch.zeros((n, TOP_K), dtype=torch.float32, device=self.device)

        order = sorted(range(n), key=lambda j: -len(raw[j]))
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 1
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
            hs = self.m(input_ids=inp_t, attention_mask=att_t, output_hidden_states=True).hidden_states
            mask = att_t[..., None].float()
            cnt = mask.sum(1).clamp(min=1.0)
            h24 = hs[-1].float()
            l12[b] = ((hs[12].float() * mask).sum(1) / cnt).cpu().numpy()
            l16[b] = ((hs[16].float() * mask).sum(1) / cnt).cpu().numpy()
            mx[b] = (h24 - 1e4 * (1.0 - mask)).max(1).values.cpu().numpy()

            # Sparse importance score per token for top-K ColBERT pruning
            tw = torch.relu(h24 @ self.sp_w + self.sp_b)  # (B, L)
            is_spec = (inp_t[..., None] == self.special).any(-1) | (att_t == 0)
            score = torch.where(is_spec, torch.full_like(tw, -1e4), tw)
            k_eff = min(TOP_K, L)
            top_v, top_idx = score.topk(k_eff, dim=1)     # (B, k_eff)
            valid = top_v > -1e3
            # Gather hidden states of top-K tokens and apply colbert_linear
            gather_idx = top_idx[..., None].expand(-1, -1, d)
            h_top = h24.gather(1, gather_idx)             # (B, k_eff, d)
            cb = torch.nn.functional.linear(h_top, self.cb_w, self.cb_b)
            cb = torch.nn.functional.normalize(cb, dim=-1)
            # Zero out invalid slots
            cb = cb * valid[..., None].float()
            b_idx = torch.tensor(b, dtype=torch.long, device=self.device)
            C[b_idx, :k_eff] = cb.half()
            C_mask[b_idx, :k_eff] = valid.float()
            i += len(b)
        return l12, l16, mx, C, C_mask


@torch.no_grad()
def colbert_kpca(C, C_mask, N, chunk=32):
    """Compute asymmetric MaxSim(all, train) and MaxSim(train, all), symmetrize on train×train,
    and return centred kernel-PCA coordinates (Z_tr, Z_te) on GPU."""
    n_all, K, d = C.shape
    C_tr = C[:N]                         # (N, K, d) fp16
    M_tr = C_mask[:N]                    # (N, K) fp32
    cnt_all = C_mask.sum(1).clamp(min=1.0)  # (n_all,)
    cnt_tr = M_tr.sum(1).clamp(min=1.0)     # (N,)

    # Flatten C_tr to (N*K, d) for fast GEMM
    C_tr_flat = C_tr.reshape(N * K, d).T  # (d, N*K) fp16
    valid_tr = (M_tr > 0).reshape(1, 1, N, K)

    S_a2t = torch.empty((n_all, N), dtype=torch.float32, device=C.device)
    S_t2a = torch.empty((n_all, N), dtype=torch.float32, device=C.device)

    for a in range(0, n_all, chunk):
        b = min(n_all, a + chunk)
        B = b - a
        # (B*K, d) @ (d, N*K) -> (B, K, N, K)
        sim = (C[a:b].reshape(B * K, d) @ C_tr_flat).view(B, K, N, K).float()
        # Mask invalid train tokens for a->t max
        sim_a2t = sim.masked_fill(~valid_tr, -1e4)
        max_a = sim_a2t.max(dim=3).values  # (B, K, N)
        S_a2t[a:b] = (max_a * C_mask[a:b, :, None]).sum(dim=1) / cnt_all[a:b, None]
        # Mask invalid query tokens for t->a max
        valid_q = (C_mask[a:b] > 0).view(B, K, 1, 1)
        sim_t2a = sim.masked_fill(~valid_q, -1e4)
        max_t = sim_t2a.max(dim=1).values  # (B, N, K)
        S_t2a[a:b] = (max_t * M_tr[None, :, :]).sum(dim=2) / cnt_tr[None, :]

    S_sym = 0.5 * (S_a2t + S_t2a)          # (n_all, N), symmetric on [:N, :N]
    G_tr = S_sym[:N].double()
    G_tr = 0.5 * (G_tr + G_tr.T)
    G_te = S_sym[N:].double()
    # Center Gram matrix and project onto PSD eigen-components
    ev, V = torch.linalg.eigh(G_tr)
    keep = ev > 1e-6 * ev[-1].clamp(min=1e-12)
    R = V[:, keep] / torch.sqrt(ev[keep])
    Z_tr = (G_tr @ R).float()
    Z_te = (G_te @ R).float()
    # Row-normalize to unit scale so β is directly comparable to dense blocks
    Z_tr = torch.nn.functional.normalize(Z_tr, dim=1)
    Z_te = torch.nn.functional.normalize(Z_te, dim=1)
    mu = Z_tr.mean(0, keepdim=True)
    return Z_tr - mu, Z_te - mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)
    ext = BGEM3AllExtractor(dev)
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

        def load_enc(key, norm=True):
            u = ideas.Task(f"{key}/{n}", 0)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all()
            if not norm:
                arr = torch.cat([u.xs, u.xv, u.xt]).float().numpy()
                return center_then_unit(arr, N, dev)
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
        xl16, xl16t = load_enc("me5l_L16", norm=False)
        zf, zft = tfidf_features(tr_txt, te_txt, dev)

        bu = torch.cat([xb, xe, xm3, xml, 0.5 * xl16, zf], 1)
        but = torch.cat([xbt, xet, xm3t, xmlt, 0.5 * xl16t, zft], 1)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        task_res = {}
        for bname, bx, bxt in (("base_m3", xm3, xm3t), ("base_ultra", bu, but)):
            W0, r0 = fit_svd(bx, y, t.K, M_mask)
            cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
            j0 = int(cv0.argmin())
            task_res[bname] = [float(cv0[j0]), float(te0[j0]), j0, r0]

        l12, l16, mx, C, C_mask = ext.extract(tr_txt + te_txt)
        zc, zct = colbert_kpca(C, C_mask, N)
        del C, C_mask
        torch.cuda.empty_cache()

        cands = {
            "m3_L12": center_then_unit(l12, N, dev),
            "m3_L16": center_then_unit(l16, N, dev),
            "m3_max": center_then_unit(mx, N, dev),
            "m3_colbert": (zc, zct),
        }
        for k, (z, zt) in cands.items():
            task_res[f"{k}_onm3"] = eval_block(xm3, xm3t, z, zt, y, yt, t.K, M_mask, folds, task_res["base_m3"])
            task_res[f"{k}_onU"] = eval_block(bu, but, z, zt, y, yt, t.K, M_mask, folds, task_res["base_ultra"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n}: "
                  f"m3 {task_res['base_m3'][1]:.4f}  U {task_res['base_ultra'][1]:.4f}  "
                  f"L16@U {task_res['m3_L16_onU']['cv'][1]:.4f}  "
                  f"max@U {task_res['m3_max_onU']['cv'][1]:.4f}  "
                  f"cb@U {task_res['m3_colbert_onU']['cv'][1]:.4f}  {(last - t0) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base_m3": r["base_m3"][1], "base_ultra": r["base_ultra"][1]}
        for k in ("m3_L12", "m3_L16", "m3_max", "m3_colbert"):
            for tag in ("onm3", "onU"):
                for sub in ("cv", "b=0.5", "b=1.0"):
                    q[f"{k}_{tag}:{sub}"] = r[f"{k}_{tag}"][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks: base_m3 {np.mean([r['base_m3'] for r in R.values()]):.4f}, "
          f"base_ultra {np.mean([r['base_ultra'] for r in R.values()]):.4f}")
    for tag, base in (("onm3", "base_m3"), ("onU", "base_ultra")):
        print(f"\n=== Added to {base} ===")
        for k in ("m3_L12", "m3_L16", "m3_max", "m3_colbert"):
            for sub in ("cv", "b=0.5"):
                line(f"  {k}_{tag}:{sub} − {base}", paired(R, f"{k}_{tag}:{sub}", base))
                line("    without Diversity", paired(R, f"{k}_{tag}:{sub}", base, no))


if __name__ == "__main__":
    main()
