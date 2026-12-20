"""BGE read sentence by sentence and paragraph by paragraph, over the whole text.

    python3 embed_units.py [--device cuda] [--nl] [--tasks A,B]

cache/mteb/bge_units/<task>.npz (nl_bge_units/ for the non-legal pool): X (rows, 5, 768) float16,
unit length, rows in the order training ++ test, with the columns
  sf          mean of all sentences, paragraphs ignored
  s1 s2 s3    a paragraph is the weighted mean of its sentences, the first and the last with weight
              1, 2, 3 and the others 1; the text is the mean of its paragraphs (each unit length)
  p1          every paragraph encoded whole; the text is their mean
Units over 510 tokens are cut into pieces of at most 510 and averaged by length. multi: rows with
more than one sentence. Tasks where under 10 % of the rows have two sentences are left out."""
import argparse
import json
import time

import numpy as np

from embed_windows import DIR, TEXTS, Encoder
from text_units import paragraphs, sentences

NAMES = ("sf", "s1", "s2", "s3", "p1")


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def weights(n, w):
    """Weights of n sentences, the first and the last w times the others; they add up to 1."""
    q = np.ones(n)
    q[0] = q[-1] = w
    return q / q.sum()


def combine(S, P):
    """S: one (sentences, d) array per paragraph, P (paragraphs, d) → the columns NAMES."""
    out = [np.concatenate(S).mean(0)]
    out += [np.mean([unit(weights(len(s), w) @ s) for s in S], 0) for w in (1, 2, 3)]
    return np.stack([unit(v) for v in (*out, P.mean(0))])


def embed_units(enc, units):
    """Unit embeddings of texts of any length."""
    ids = enc.tok(units, add_special_tokens=False, verbose=False)["input_ids"]
    parts, owner = [], []
    for i, t in enumerate(ids):
        m = max(1, -(-len(t) // 510))
        cut = [round(len(t) * q / m) for q in range(m + 1)]
        parts += [t[a:b] for a, b in zip(cut, cut[1:])]
        owner += [i] * m
    E, out = enc(parts), np.zeros((len(units), 768), np.float32)
    np.add.at(out, owner, E * np.array([max(len(p), 1) for p in parts], np.float32)[:, None])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nl", action="store_true")
    ap.add_argument("--tasks")
    a = ap.parse_args()
    out_dir = DIR / ("nl_bge_units" if a.nl else "bge_units")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = a.tasks.split(",") if a.tasks else (DIR / ("nl_tasks.txt" if a.nl else "tasks.txt")).read_text().split()
    enc, t0, last, kept = Encoder(a.device), time.time(), 0.0, 0
    for k, n in enumerate(names):
        if (out_dir / f"{n}.npz").exists():
            continue
        d = json.load(open(TEXTS / f"{n}.json"))
        rows = [[sentences(p) for p in paragraphs(t)] for t in d["tr"] + d["te"]]
        pars = [paragraphs(t) for t in d["tr"] + d["te"]]
        multi = np.array([sum(map(len, r)) > 1 for r in rows])
        if multi.mean() < 0.1:
            continue
        X, part, size, total = [], [], 0, 0            # in parts: arXiv papers have 10⁶ sentences
        for i, (r, p) in enumerate(zip(rows, pars)):
            part.append((r, p))
            size += len(p) + sum(map(len, r))
            if size < 100_000 and i + 1 < len(rows):
                continue
            place = {}                                 # equal units are encoded once
            for r, p in part:
                for u in [*p, *(s for q in r for s in q)]:
                    place.setdefault(u, len(place))
            E = embed_units(enc, list(place))
            X += [combine([E[[place[s] for s in q]] for q in r], E[[place[u] for u in p]]).astype(np.float16) for r, p in part]
            total, part, size = total + len(place), [], 0
        X = np.stack(X)
        assert np.isfinite(X).all()
        tmp = out_dir / f"{n}.tmp.npz"
        np.savez(tmp, X=X, multi=multi)
        tmp.rename(out_dir / f"{n}.npz")
        kept += 1
        if time.time() - last >= 55 or kept <= 2:
            last = time.time()
            print(f"[{time.strftime('%T')}] {k + 1}/{len(names)} {n}: {total} units, {(last - t0) / 60:.1f} min, "
                  f"left {(last - t0) / (k + 1) * (len(names) - k - 1) / 60:.0f} min", flush=True)
    print(f"[{time.strftime('%T')}] done: {kept} new tasks, {len(list(out_dir.glob('NL_*.npz' if a.nl else '*.npz')))} in all", flush=True)


if __name__ == "__main__":
    main()
