"""Held-out confirmation benchmark: fresh splits (1-3) and non-legal task pools.

Addresses two methodological gaps of the split-0 100-task MTEB dev search:
1. Adaptive split-0 reuse: re-evaluates winning ideas and external baselines on fresh
   unseen MTEB splits (`--mode splits --splits 1 2 3`) without refitting design choices.
2. LegalBench skew (64% of dev tasks, 100% of `new`): evaluates LR, LR-BMA, SSLR,
   SSLR+LR full-grid BMA, and external baselines on cached non-legal pools
   (`img`, `tab`, `pair`, `massive`, `ml_bgem3`) plus `new` / `new_minilm`.

Usage:
    python3 confirm_splits.py --mode splits --splits 1 2 3 --encs bge minilm --device cuda
    python3 confirm_splits.py --mode heldout --pools img tab pair massive ml_bgem3 --device cuda
    python3 confirm_splits.py --summarize            # pure stdlib: writes research/confirmation.md
"""
import argparse
import json
import math
import pathlib
import time
from collections import defaultdict

from ideas_summary import cluster_stats, family

HERE = pathlib.Path(__file__).parent
CACHE = HERE / "cache" / "mteb"
OUT = HERE / "results" / "confirm"
DOC = HERE.parent / "research" / "confirmation.md"

DEFAULT_SPLIT_MODELS = ["3210", "721", "0", "720", "325", "3250", "327", "3270",
                        "332", "3320", "338", "3380", "278", "507", "508"]
DEFAULT_HELDOUT_MODELS = ["3210", "721", "0", "720", "325", "3250", "327", "3270",
                          "332", "3320", "338", "3380", "278"]
DEFAULT_POOLS = ["img", "tab", "pair", "massive", "ml_bgem3", "new", "new_minilm"]


def _eval_zero_and_bma(t):
    """Run idea 0 once and derive 3210 (LR), 721 (LR-BMA), 0 (SSLR ref), 720 (SSLR+LR BMA)
    from the exact same fitted models — zero redundant fitting."""
    import numpy as np
    import torch
    import sslr
    from ideas import BACKOFF, GRID16, fit_score, p_true

    m_lr = sslr.fit(t.xs, t.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, t.K)
    lv = p_true(m_lr, t.xv, None, t.yv).cpu().numpy()
    lt = p_true(m_lr, t.xt, None, t.yt).cpu().numpy()
    lr_scores = sslr.score(m_lr, t.xt, None, t.yt, False)

    cand_ref, pvs, pts = [], [], []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        c, m = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g}", coef="shared")
        cand_ref += c
        pvs.append(p_true(m, t.xv, Fv, t.yv).cpu().numpy())
        pts.append(p_true(m, t.xt, Ft, t.yt).cpu().numpy())
    rv, rt = np.concatenate(pvs), np.concatenate(pts)

    nll = lambda p: -np.log2(np.clip(p, 1e-12, 1.0))
    ln2 = math.log(2.0)

    # 3210: validation-best LR
    i_lr = int(np.argmin(nll(lv).mean(1)))
    res = {
        "3210": (float(nll(lv[i_lr]).mean()), float(nll(lt[i_lr]).mean()),
                 float(lr_scores[i_lr][1]), f"LR C={sslr.CS_FINE[i_lr]:g}"),
    }
    # 721: full-grid LR-BMA
    sl = -nll(lv).sum(1) * ln2
    wl = np.exp(sl - sl.max()); wl /= wl.sum()
    res["721"] = (float(nll(wl @ lv).mean()), float(nll(wl @ lt).mean()), None,
                  f"LR-BMA neff={1.0 / float(wl @ wl):.1f}")
    # 0: validation-best SSLR reference
    vb0, tb0, acc0, tag0 = min(cand_ref, key=lambda c: c[0])
    res["0"] = (float(vb0), float(tb0), float(acc0), tag0)
    # 720: exact full-grid BMA (96 SSLR + 21 LR, equal 1/2 family prior)
    sr = -nll(rv).sum(1) * ln2 - math.log(len(rv))
    sl2 = -nll(lv).sum(1) * ln2 - math.log(len(lv))
    s = np.concatenate([sr, sl2])
    w = np.exp(s - s.max()); w /= w.sum()
    res["720"] = (float(nll(w @ np.vstack([rv, lv])).mean()),
                  float(nll(w @ np.vstack([rt, lt])).mean()), None,
                  f"full-BMA w_ref={float(w[:len(rv)].sum()):.3g}")
    return res


def run_task(pool_label, task_name, split, models, device, threads):
    import torch
    import ideas
    import ideas_b, ideas_combo, ideas_e2, ideas_next, ideas_s4, ideas_s5, ideas_wave1b, ideas_x, ideas_x2  # noqa: F401,E401

    torch.set_num_threads(threads)
    torch.set_default_device(device)
    torch.set_default_dtype(torch.float64)

    want = [m for m in models if not (OUT / pool_label / m / f"{task_name.replace('/', '__')}_s{split}.json").exists()]
    if not want:
        return
    t0 = time.time()
    t = ideas.Task(task_name, split)

    core = {"0", "720", "721", "3210"}
    if any(m in core for m in want):
        core_res = _eval_zero_and_bma(t)
        for m in want:
            if m in core_res:
                vb, tb, acc, tag = core_res[m]
                _write(pool_label, m, task_name, split, vb, tb, acc, tag, time.time() - t0, device)

    for m in want:
        if m in core:
            continue
        t1 = time.time()
        cand = ideas.IDEAS[int(m)](t)
        vb, tb, acc, tag = min(cand, key=lambda c: c[0])
        _write(pool_label, m, task_name, split, vb, tb, acc, tag, time.time() - t1, device)


def _write(pool_label, model_id, task_name, split, vb, tb, acc, tag, seconds, device):
    d = OUT / pool_label / str(model_id)
    d.mkdir(parents=True, exist_ok=True)
    stem = task_name.replace("/", "__")
    json.dump({
        "pool": pool_label, "model": str(model_id), "task": task_name, "split": split,
        "val_bits": float(vb), "bits": float(tb),
        "acc": None if acc is None else float(acc),
        "tag": tag, "seconds": round(seconds, 2), "device": device,
    }, open(d / f"{stem}_s{split}.json", "w"), ensure_ascii=False)


def summarize():
    """Pure-stdlib summary of all confirmation JSONs under proto/results/confirm/."""
    if not OUT.exists():
        print("No confirmation results yet in", OUT)
        return
    lines = [
        "# Held-out & fresh-split confirmation results",
        "",
        "Generated by `proto/confirm_splits.py --summarize`.",
        "All Δ values are in **bits/label** (negative = better) against plain LR (`3210`) "
        "and SSLR reference (`0`), with family-clustered SEs (`cSE`) and macro-family means.",
        "",
    ]
    for pool_dir in sorted(p for p in OUT.iterdir() if p.is_dir()):
        pool = pool_dir.name
        by_model = defaultdict(dict)
        for mdir in sorted(p for p in pool_dir.iterdir() if p.is_dir()):
            for f in sorted(mdir.glob("*.json")):
                d = json.load(open(f))
                by_model[mdir.name][(d["task"], d["split"])] = d["bits"]
        if not by_model:
            continue
        lines += [
            f"## Pool: `{pool}`",
            "",
            "| Model | n | Mean bits | Δ vs LR (`3210`) ± cSE (macro) | Δ vs ref (`0`) ± cSE (macro) | Beats LR [W/N] |",
            "| --- | ---: | ---: | --- | --- | --- |",
        ]
        lr_map = by_model.get("3210", {})
        ref_map = by_model.get("0", {})
        for mid in sorted(by_model, key=lambda m: sum(by_model[m].values()) / len(by_model[m])):
            mp = by_model[mid]
            mean_b = sum(mp.values()) / len(mp)

            def _vs(base):
                # Average across splits per task first so multi-split runs stay paired by task.
                per_t = defaultdict(list)
                for (task, sp), val in mp.items():
                    if (task, sp) in base:
                        per_t[task].append(val - base[(task, sp)])
                td = [(t, sum(v) / len(v)) for t, v in sorted(per_t.items())]
                return cluster_stats(td)

            s_lr = _vs(lr_map) if lr_map else None
            s_ref = _vs(ref_map) if ref_map else None
            fmt = lambda s: f"{s['mean']:+.4f} ± {s['cse']:.4f} ({s['macro']:+.4f})" if s else "—"
            wn = f"{s_lr['wins']}/{s_lr['wins'] + s_lr['losses']} (p={s_lr['p']:.2g})" if s_lr else "—"
            lines.append(f"| `{mid}` | {len(mp)} | {mean_b:.4f} | {fmt(s_lr)} | {fmt(s_ref)} | {wn} |")
        lines.append("")
    DOC.write_text("\n".join(lines) + "\n")
    print("Wrote", DOC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["splits", "heldout"], default="splits")
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--encs", nargs="+", default=["bge", "minilm"])
    ap.add_argument("--pools", nargs="+", default=DEFAULT_POOLS)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    if args.summarize:
        summarize()
        return

    if args.mode == "splits":
        tasks = (CACHE / "tasks.txt").read_text().split()
        models = args.models or DEFAULT_SPLIT_MODELS
        for enc in args.encs:
            prefix = "" if enc == "bge" else f"{enc}/"
            for sp in args.splits:
                for task in tasks:
                    run_task(f"mteb_{enc}_s{sp}", prefix + task, sp, models, args.device, args.threads)
    else:
        models = args.models or DEFAULT_HELDOUT_MODELS
        for pool in args.pools:
            pdir = CACHE / pool
            if not pdir.exists():
                print(f"Skipping missing pool: {pool}")
                continue
            for f in sorted(pdir.glob("*.npz")):
                run_task(f"heldout_{pool}", f"{pool}/{f.stem}", 0, models, args.device, args.threads)
    summarize()


if __name__ == "__main__":
    main()
