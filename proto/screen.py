"""screen.py <idea>: the MiniLM screen in front of the BGE runs (see research/screening.md).

Exit 0: run BGE (MiniLM not significantly worse than its reference, or the idea is not
        screened); 1: skip BGE (MiniLM worse by more than 2 standard errors);
        2: pending (MiniLM side not finished yet).
"""
import sys
from pathlib import Path

from ideas_summary import TRACK_D, load, stats

RES = Path(__file__).parent / "results/ideas"
N_TASKS = 100
N_DONE = 95                               # screen once this many MiniLM tasks are in
OVERRIDE = RES / "bge_always.txt"         # ideas that run on BGE whatever MiniLM says


def verdict(i):
    if not 1 <= i <= 400:
        return 0, "not screened (variants, references, dumps)"
    if str(i) in TRACK_D:
        return 0, "not screened (Track D external baseline — always run on both encoders)"
    if OVERRIDE.exists() and str(i) in OVERRIDE.read_text().split():
        return 0, "override"
    s = stats([r for r in load(i) if r[0] == "minilm"])
    n = s["n"] if s else 0
    if n < N_DONE:                       # failed.txt is not used: it keeps failures since rerun
        return 2, f"pending: MiniLM {n}/{N_TASKS}"
    se = max(s["se"], s.get("cse", s["se"]))
    if s["mean"] - 2 * se > 0:
        return 1, f"skip BGE: MiniLM Δ={s['mean']:+.4f} ± {se:.4f} (cSE={s['cse']:.4f})"
    return 0, f"run BGE: MiniLM Δ={s['mean']:+.4f} ± {se:.4f} (cSE={s['cse']:.4f})"


if __name__ == "__main__":
    i = int(sys.argv[1])
    cache = RES / str(i) / "screen.txt"          # the verdict, once all 100 MiniLM tasks are in
    if cache.exists():
        code, why = int(cache.read_text().split()[0]), cache.read_text().split(" ", 1)[1].strip()
    else:
        code, why = verdict(i)
        if code != 2 and 1 <= i <= 400 and len(list((RES / str(i)).glob("minilm__*.json"))) >= N_TASKS:
            cache.write_text(f"{code} {why}\n")
    if len(sys.argv) > 2:
        print(why)
    sys.exit(code)
