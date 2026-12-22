"""Creative Experiment F: Zero-extra-pass 2/3-depth middle-layer taps (L8/12) and token-max pooling
of the existing 619+e5 encoders (BGE-base and e5-small), screened directly next to [BGE; e5; TF-IDF].
Also caches raw middle-layer / token-max tensors for bge, nl_bge, new (including me5l_L16 and me5l_max).
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python midlayer_screen.py [--report]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE, TEXTS
from gpt2_cov_bench import center_then_unit
from ideas_x import texts
from joint_screen_bench import eval_block, fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified

OUT = HERE / "results" / "midlayer_screen.json"


def pool_tasks(enc):
    own = DIR / enc / "tasks.txt"
    return own.read_text().split() if own.exists() else (DIR / "tasks.txt").read_text().split()


def cache_taps(repo, prefix, mid_layer, key_mid, key_max, pools, max_len=512, budget=8192):
    """One forward pass per task -> save raw float16 mid-layer mean and final-layer token-max."""
    from transformers import AutoModel, AutoTokenizer
    needed = []
    for pool in pools:
        ref_dir = DIR / pool if pool != "bge" else DIR
        d_mid = DIR / (f"nl_{key_mid}" if pool.startswith("nl_") else key_mid)
        d_max = DIR / (f"nl_{key_max}" if pool.startswith("nl_") else key_max)
        d_mid.mkdir(parents=True, exist_ok=True)
        d_max.mkdir(parents=True, exist_ok=True)
        for n in pool_tasks(pool):
            if not (d_mid / f"{n}.npz").exists() or not (d_max / f"{n}.npz").exists():
                needed.append((pool, ref_dir, d_mid, d_max, n))
    if not needed:
        return
    print(f"Caching {key_mid} + {key_max} ({repo}, L{mid_layer}) for {len(needed)} tasks...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModel.from_pretrained(repo).cuda().half().eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    dim = m.config.hidden_size
    t0 = time.time()
    for i, (pool, ref_dir, d_mid, d_max, n) in enumerate(needed):
        d = json.load(open(TEXTS / f"{n}.json"))
        ref = np.load(ref_dir / f"{n}.npz")
        seq = [prefix + s[:max_len * 8] for s in d["tr"] + d["te"]]
        raw = tok(seq, add_special_tokens=True, truncation=True, max_length=max_len, verbose=False)["input_ids"]
        nt = len(raw)
        out_mid = np.zeros((nt, dim), np.float32)
        out_max = np.zeros((nt, dim), np.float32)
        order = sorted(range(nt), key=lambda j: -len(raw[j]))
        pos = 0
        with torch.no_grad():
            while pos < nt:
                L = len(raw[order[pos]])
                bs = max(1, min(64, budget // max(L, 1)))
                b = order[pos:pos + bs]
                inp = np.full((len(b), L), pad_id, dtype=np.int64)
                att = np.zeros((len(b), L), dtype=np.int64)
                for r, j in enumerate(b):
                    q = raw[j]
                    inp[r, :len(q)] = q
                    att[r, :len(q)] = 1
                inp_t = torch.from_numpy(inp).cuda()
                att_t = torch.from_numpy(att).cuda()
                hs = m(input_ids=inp_t, attention_mask=att_t, output_hidden_states=True).hidden_states
                mask = att_t[..., None].float()
                cnt = mask.sum(1).clamp(min=1.0)
                h_mid = hs[mid_layer].float()
                h_end = hs[-1].float()
                out_mid[b] = ((h_mid * mask).sum(1) / cnt).cpu().numpy()
                out_max[b] = (h_end - 1e4 * (1.0 - mask)).max(1).values.cpu().numpy()
                pos += len(b)
        h = len(d["tr"])
        for out_dir, arr in ((d_mid, out_mid), (d_max, out_max)):
            tmp = out_dir / f"{n}.tmp.npz"
            np.savez_compressed(tmp, xtr=arr[:h].astype(np.float32), ytr=ref["ytr"],
                                xte=arr[h:].astype(np.float32), yte=ref["yte"])
            os.replace(tmp, out_dir / f"{n}.npz")
        if (i + 1) % 25 == 0 or i + 1 == len(needed):
            print(f"  [{time.strftime('%T')}] {key_mid} {i + 1}/{len(needed)} ({pool}/{n}) {(time.time() - t0) / 60:.1f} min", flush=True)
    del m
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)

    pools = ("bge", "nl_bge", "new")
    cache_taps("BAAI/bge-base-en-v1.5", "", 8, "bge_L8", "bge_max", pools)
    cache_taps("intfloat/e5-small-v2", "query: ", 8, "e5_L8", "e5_max", pools)
    cache_taps("intfloat/multilingual-e5-large", "query: ", 16, "me5l_L16", "me5l_max", pools)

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

        u = ideas.Task(f"e5/{n}", 0)
        assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
        xb = torch.cat([t.xs, t.xv]).float().to(dev)
        xbt = t.xt.float().to(dev)
        mb = xb.mean(0)
        xb, xbt = xb - mb, xbt - mb
        xe = torch.nn.functional.normalize(torch.cat([u.xs, u.xv]).float().to(dev), dim=1)
        xet = torch.nn.functional.normalize(u.xt.float().to(dev), dim=1)
        me = xe.mean(0)
        xe, xet = xe - me, xet - me
        zf, zft = tfidf_features(tr_txt, te_txt, dev)
        bx, bxt = torch.cat([xb, xe, zf], 1), torch.cat([xbt, xet, zft], 1)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        W0, r0 = fit_svd(bx, y, t.K, M_mask)
        cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
        j0 = int(cv0.argmin())
        task_res = {"base_j": [float(cv0[j0]), float(te0[j0]), j0, r0]}

        def load_raw_tap(key):
            q = ideas.Task(f"{key}/{n}", 0)
            assert len(q.xs) == len(t.xs) and (q.yt == t.yt).all()
            arr = torch.cat([q.xs, q.xv, q.xt]).float().numpy()
            return center_then_unit(arr, N, dev)

        b8, b8t = load_raw_tap("bge_L8")
        bm, bmt = load_raw_tap("bge_max")
        e8, e8t = load_raw_tap("e5_L8")
        em, emt = load_raw_tap("e5_max")
        both, botht = torch.cat([b8, e8], 1) / 2 ** 0.5, torch.cat([b8t, e8t], 1) / 2 ** 0.5

        for k, (z, zt) in (("bge_L8", (b8, b8t)), ("bge_max", (bm, bmt)),
                           ("e5_L8", (e8, e8t)), ("e5_max", (em, emt)),
                           ("both_L8", (both, botht))):
            task_res[k] = eval_block(bx, bxt, z, zt, y, yt, t.K, M_mask, folds, task_res["base_j"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 1 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n}: "
                  f"base_j {task_res['base_j'][1]:.4f}  bge_L8 {task_res['bge_L8']['cv'][1]:.4f}  "
                  f"e5_L8 {task_res['e5_L8']['cv'][1]:.4f}  both_L8 {task_res['both_L8']['cv'][1]:.4f}  "
                  f"{(last - t0) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base_j": r["base_j"][1]}
        for k in ("bge_L8", "bge_max", "e5_L8", "e5_max", "both_L8"):
            for sub in ("cv", "b=0.5", "b=1.0"):
                q[f"{k}:{sub}"] = r[k][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks, base_j [BGE; e5; TF-IDF] LR {np.mean([r['base_j'] for r in R.values()]):.4f} bits")
    for k in ("bge_L8", "bge_max", "e5_L8", "e5_max", "both_L8"):
        print(f"\n--- {k} ---")
        for sub in ("cv", "b=0.5"):
            line(f"  {k}:{sub} − base_j", paired(R, f"{k}:{sub}", "base_j"))
            line("    without Diversity", paired(R, f"{k}:{sub}", "base_j", no))


if __name__ == "__main__":
    main()
