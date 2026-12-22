"""Creative Experiment D: Larger / longer-context / different-objective encoders (bge-m3 512 & 2048,
multilingual-e5-large, LaBSE) screened directly next to [BGE; e5; TF-IDF] and [BGE; e5; mpnet; TF-IDF].
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python big_enc_bench.py [--tasks A,B] [--report]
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
from joint_screen_bench import eval_block, fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified

OUT = HERE / "results" / "big_enc_bench.json"


class HFEncoder:
    def __init__(self, repo, pooling="cls", prefix="", max_len=512, device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.m = AutoModel.from_pretrained(repo).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        self.pooling = pooling
        self.prefix = prefix
        self.max_len = max_len
        self.device = device
        self.dim = self.m.config.hidden_size

    @torch.no_grad()
    def encode(self, seq, budget=8192):
        # Pre-truncate long strings safely (8 chars/token upper bound) to keep tokenization fast
        cap = self.max_len * 8
        pre = [self.prefix + s[:cap] for s in seq]
        raw = self.tok(pre, add_special_tokens=True, truncation=True, max_length=self.max_len,
                       verbose=False)["input_ids"]
        n = len(raw)
        out = np.zeros((n, self.dim), np.float32)
        order = sorted(range(n), key=lambda j: -len(raw[j]))
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        i = 0
        while i < n:
            L = len(raw[order[i]])
            bs = max(1, min(64, budget // max(L, 1)))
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
            if self.pooling == "cls":
                e = h[:, 0]
            else:
                mask = att_t[..., None].float()
                e = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            e = torch.nn.functional.normalize(e, dim=1)
            out[b] = e.cpu().numpy()
            i += len(b)
        return out


def encode_all_tasks(names, key, repo, pooling, prefix, max_len, budget=8192):
    """Cache embeddings to cache/mteb/<key>/<task>.npz (reusable by family_dump!)."""
    out_dir = DIR / key
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (out_dir / f"{n}.npz").exists()]
    if not todo:
        return
    print(f"Encoding {key} ({repo}, max_len={max_len}) for {len(todo)} tasks...", flush=True)
    enc = HFEncoder(repo, pooling=pooling, prefix=prefix, max_len=max_len, device="cuda")
    t0, last = time.time(), 0.0
    for i, n in enumerate(todo):
        d = json.load(open(HERE / "cache/mteb_texts" / f"{n}.json"))
        ref = np.load(DIR / f"{n}.npz")
        T = d["tr"] + d["te"]
        x = enc.encode(T, budget=budget)
        h = len(d["tr"])
        tmp = out_dir / f"{n}.tmp.npz"
        np.savez_compressed(tmp, xtr=x[:h], ytr=ref["ytr"], xte=x[h:], yte=ref["yte"])
        tmp.rename(out_dir / f"{n}.npz")
        if time.time() - last >= 30 or i + 1 == len(todo) or i < 1:
            last = time.time()
            print(f"  [{time.strftime('%T')}] {key} {i + 1}/{len(todo)} {n} {x.shape} "
                  f"{(last - t0) / 60:.1f} min", flush=True)
    del enc
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()

    # Step 1: encode & cache each big encoder once (so we can reuse in family_dump if any wins!)
    SPECS = [
        ("bgem3_512", "BAAI/bge-m3", "cls", "", 512, 8192),
        ("bgem3_2048", "BAAI/bge-m3", "cls", "", 2048, 8192),
        ("me5l", "intfloat/multilingual-e5-large", "mean", "query: ", 512, 8192),
        ("labse", "sentence-transformers/LaBSE", "cls", "", 512, 8192),
    ]
    for spec in SPECS:
        encode_all_tasks(names, *spec)

    # Step 2: screen each encoder next to base_2 = [BGE; e5; TF-IDF] and base_3 = [BGE; e5; mpnet; TF-IDF]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [n for n in names if n not in res]
    t0, last = time.time(), 0.0
    for i, n in enumerate(todo):
        t = ideas.Task(n, 0)
        if t.K < 2:
            continue
        ts, tv, tt = texts(t)
        tr_txt, te_txt = list(ts) + list(tv), list(tt)
        N = len(tr_txt)

        def load_enc(prefix_name):
            u = ideas.Task(f"{prefix_name}/{n}", 0)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
            tr = torch.nn.functional.normalize(torch.cat([u.xs, u.xv]).float().to(dev), dim=1)
            te = torch.nn.functional.normalize(u.xt.float().to(dev), dim=1)
            mu = tr.mean(0)
            return tr - mu, te - mu

        xb = torch.cat([t.xs, t.xv]).float().to(dev)
        xbt = t.xt.float().to(dev)
        mb = xb.mean(0)
        xb, xbt = xb - mb, xbt - mb
        xe, xet = load_enc("e5")
        xm, xmt = load_enc("mpnet")
        zf, zft = tfidf_features(tr_txt, te_txt, dev)

        b2, b2t = torch.cat([xb, xe, zf], 1), torch.cat([xbt, xet, zft], 1)
        b3, b3t = torch.cat([xb, xe, xm, zf], 1), torch.cat([xbt, xet, xmt, zft], 1)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        task_res = {}
        for bname, bx, bxt in (("base_2", b2, b2t), ("base_3", b3, b3t)):
            W0, r0 = fit_svd(bx, y, t.K, M_mask)
            cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
            j0 = int(cv0.argmin())
            task_res[bname] = [float(cv0[j0]), float(te0[j0]), j0, r0]

        for k in ("bgem3_512", "bgem3_2048", "me5l", "labse"):
            z, zt = load_enc(k)
            # Alone
            Wa, ra = fit_svd(z, y, t.K, M_mask)
            cva, tea = bits(held_out(Wa[1:], z, folds), y), bits(logits(Wa[0], zt), yt)
            ja = int(cva.argmin())
            task_res[f"{k}_alone"] = [float(cva[ja]), float(tea[ja]), ja, ra]
            task_res[f"{k}_on2"] = eval_block(b2, b2t, z, zt, y, yt, t.K, M_mask, folds, task_res["base_2"])
            task_res[f"{k}_on3"] = eval_block(b3, b3t, z, zt, y, yt, t.K, M_mask, folds, task_res["base_3"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n}: "
                  f"b2 {task_res['base_2'][1]:.4f}  b3 {task_res['base_3'][1]:.4f}  "
                  f"m3_2k@3 {task_res['bgem3_2048_on3']['cv'][1]:.4f}  "
                  f"me5l@3 {task_res['me5l_on3']['cv'][1]:.4f}  "
                  f"labse@3 {task_res['labse_on3']['cv'][1]:.4f}  {(last - t0) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base_2": r["base_2"][1], "base_3": r["base_3"][1]}
        for k in ("bgem3_512", "bgem3_2048", "me5l", "labse"):
            q[f"{k}_alone"] = r[f"{k}_alone"][1]
            for tag in ("on2", "on3"):
                for sub in ("cv", "b=0.5", "b=1.0"):
                    q[f"{k}_{tag}:{sub}"] = r[f"{k}_{tag}"][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks: base_2 [BGE;e5;TFIDF] {np.mean([r['base_2'] for r in R.values()]):.4f}, "
          f"base_3 [+mpnet] {np.mean([r['base_3'] for r in R.values()]):.4f}")
    print("\n--- Standalone LR bits ---")
    for k in ("bgem3_512", "bgem3_2048", "me5l", "labse"):
        print(f"  {k:12s}: all {np.mean([r[f'{k}_alone'] for r in R.values()]):.4f}  "
              f"noDiv {np.mean([r[f'{k}_alone'] for t, r in R.items() if no(t)]):.4f}")
    for tag, base in (("on2", "base_2"), ("on3", "base_3")):
        print(f"\n=== Added to {base} ===")
        for k in ("bgem3_512", "bgem3_2048", "me5l", "labse"):
            for sub in ("cv", "b=0.5", "b=1.0"):
                line(f"  {k}_{tag}:{sub} − {base}", paired(R, f"{k}_{tag}:{sub}", base))
                if sub in ("cv", "b=0.5"):
                    line("    without Diversity", paired(R, f"{k}_{tag}:{sub}", base, no))
        line(f"  bgem3_2048 − bgem3_512 ({tag}:cv)", paired(R, f"bgem3_2048_{tag}:cv", f"bgem3_512_{tag}:cv"))
        line("    without Diversity", paired(R, f"bgem3_2048_{tag}:cv", f"bgem3_512_{tag}:cv", no))


if __name__ == "__main__":
    main()
