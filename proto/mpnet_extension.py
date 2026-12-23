"""Compare adding MPNet to 619 + e5 on matched tasks. See research/mpnet_extension.md."""
import argparse
import json
from pathlib import Path

import numpy as np

from added_family import family, paired
from portfolios import PORTFOLIOS, extended, load, score

HERE = Path(__file__).parent


def compare(pool):
    enc, split = pool.split(":")
    root = HERE / "cache/mteb"
    tasks = (root / ("." if enc == "bge" else enc) / "tasks.txt").read_text().split()
    base = "619c" if enc == "bge" else "619"
    variants = {"baseline": PORTFOLIOS[base + "+e5"], "mpnet": PORTFOLIOS[base + "+e5+mpnet"]}
    if enc == "small_legal":
        variants["triple"] = extended(base, "j_e5", "j_all")
    dumps = load(enc, split)
    rows = {}
    for task in tasks:
        data = dumps[task]
        rows[task] = {name: score(data, prior)[0] for name, prior in variants.items()}
    print(pool, len(rows), "tasks")
    for label, subset in [("all", rows), ("without Diversity", {
            t: r for t, r in rows.items() if family(t) != "legal: Diversity"})]:
        if label != "all" and len(subset) == len(rows):
            continue
        print(label, {k: round(float(np.mean([r[k] for r in subset.values()])), 6) for k in variants})
        for name in list(variants)[1:]:
            delta, se, wins, total, p = paired(subset, name, "baseline")
            losses = sum(r[name] - r["baseline"] > 1e-6 for r in subset.values())
            uncertainty = f" ± {se:.6f}" if np.isfinite(se) else " (one cluster)"
            print(f"  {name} − baseline {delta:+.6f}{uncertainty}  "
                  f"{wins} wins, {losses} losses, {total - wins - losses} ties, sign p = {p:.3g}")
    if enc == "new":
        for f in sorted({family(t) for t in rows}):
            changes = [r["mpnet"] - r["baseline"] for t, r in rows.items() if family(t) == f]
            print(f"  {f} ({len(changes)}) {np.mean(changes):+.6f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="+", choices=["bge:0", "bge:1", "nl_bge:0", "small_legal:0", "new:0"])
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    results = {pool: compare(pool) for pool in args.pools}
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
