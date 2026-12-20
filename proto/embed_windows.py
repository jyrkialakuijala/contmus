"""Multi-resolution BGE: every text is also encoded through shorter windows that share an anchor.

    python3 embed_windows.py [--device cuda] [--nl] [--tasks A,B]

Windows of 510, 254, 126 and 62 tokens (+ [CLS] and [SEP]: 512, 256, 128, 64) at the centre, the
tail or the head of the token sequence; a window longer than the text is the whole text. Saved as
cache/mteb/bge_win/<task>.npz: X (rows, 3 anchors c/t/h, 4 sizes 510…62, 768), float16, unit
length, rows in the order training ++ test of the task's own npz. The whole text (≤ 510 tokens)
and the head window of 510 are the cached embeddings, everything else is encoded here.

--snap neg | sent: centre and tail windows whose start is moved back (never past 510 tokens in all),
saved in bge_win_<snap>/ with 2 anchors (c, t), reusing the ranges already in bge_win/:
  neg    to a negation cue ending within the 3 tokens before the window (no, not, n't, without,
         unless, "opposite of", …), and to the start of a word
  sent   to the start of the sentence if that is at most w/4 tokens back, else as neg

--trim: for every w of 254, 126, 62 at the centre and the tail, 8 windows of w … 1.5 w tokens with
the same anchor are encoded. bge_win_trim/ keeps the mean of the 4 closest to the mean of all 8
(a trimmed mean), bge_win_mean8/ the mean of all 8 (the control); both scaled to unit length.
--trim --snap neg: both strategies, the trimmed mean of 8 windows whose starts are moved back by
the `neg` rule: bge_win_trimneg/ (and its plain mean, bge_win_mean8neg/).
On the GPU: fp16, small batches and at most 2 GB, as it is shared with llama-server."""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).parent
DIR, TEXTS = HERE / "cache" / "mteb", HERE / "cache" / "mteb_texts"
SIZES, ANCHORS = (510, 254, 126, 62), "cth"
MODEL = "BAAI/bge-base-en-v1.5"


def span(n, w, anchor):
    """Token range of the window of w tokens in a text of n tokens."""
    if n <= w:
        return 0, n
    a = {"h": 0, "t": n - w, "c": (n - w) // 2}[anchor]
    return a, a + w


CUES = """no not never none nor neither without cannot unless except hardly barely scarcely rarely nothing nobody
nowhere lack lacks lacking absent fails failed failure refuse refused denied deny unable excluding excluded
prohibited""".split()
PHRASES = [p.split() for p in ("opposite of", "instead of", "rather than", "other than", "far from")]
ENDS = {".", ";", "!", "?"}


def snap(toks, a, b, w, how):
    """Start of the window [a, b) of nominal size w moved back by the rule `how`."""
    if a == 0:
        return a
    lo = max(0, b - 510)                               # the encoder takes 510 tokens
    if how == "sent":
        for e in range(a, max(a - w // 4, 1) - 1, -1):
            if toks[e - 1] in ENDS or e == 1:
                return max(e if toks[e - 1] in ENDS else 0, lo)
    s = a
    for e in range(a - 1, max(a - 4, -1), -1):         # e: last token of a cue
        if toks[e] in CUES:
            s = e
        elif e >= 1 and toks[e - 1:e + 1] in PHRASES:
            s = e - 1
        elif e >= 2 and toks[e - 1:e + 1] == ["'", "t"]:
            s = e - 2                                  # don ' t
    while s > 0 and toks[s].startswith("##"):
        s -= 1
    return max(s, lo)


def trimmed(E, keep):
    """E (m, d) unit rows → (trimmed mean of the `keep` rows closest to the mean, mean), unit length."""
    u = E.mean(0)
    best = np.argsort(-(E @ u), kind="stable")[:keep]  # unit rows: closest = largest inner product
    return tuple(v / max(np.linalg.norm(v), 1e-12) for v in (E[best].mean(0), u))


def trim_main(enc, names, base, how=None):
    dirs = [base.with_name(f"{base.name}_{k}") for k in (f"trim{how or ''}", f"mean8{how or ''}")]
    for q in dirs:
        q.mkdir(parents=True, exist_ok=True)
    names = [n for n in names if not all((q / f"{n}.npz").exists() for q in dirs)]
    t0 = last = time.time()
    for k, n in enumerate(names):
        d = json.load(open(TEXTS / f"{n}.json"))
        ids = enc.tok(d["tr"] + d["te"], add_special_tokens=False, verbose=False)["input_ids"]
        with np.load(base / f"{n}.npz") as z:
            B = z["X"][:, :2]
        out, todo, places = [B.copy(), B.copy()], {}, {}
        for r, t in enumerate(ids):
            toks = enc.tok.convert_ids_to_tokens(t) if how else None
            for i, c in enumerate("ct"):
                for j, w in enumerate(SIZES[1:], 1):
                    if len(t) > w:
                        R = [span(len(t), round(w * (1 + m / 14)), c) for m in range(8)]
                        if how:
                            R = [(snap(toks, *q, q[1] - q[0], how), q[1]) for q in R]
                        places[r, i, j] = [todo.setdefault((r, q), len(todo)) for q in R]
        E = enc([ids[r][q[0]:q[1]] for r, q in todo]) if todo else None
        for (r, i, j), w8 in places.items():
            out[0][r, i, j], out[1][r, i, j] = trimmed(E[w8], 4)
        for q, X in zip(dirs, out):
            tmp = q / f"{n}.tmp.npz"
            np.savez(tmp, X=X)
            tmp.rename(q / f"{n}.npz")
        if time.time() - last >= 55 or k + 1 == len(names) or k < 2:
            last = time.time()
            print(f"[{time.strftime('%T')}] trim {k + 1}/{len(names)} {n}: {len(todo)} windows, {(last - t0) / 60:.1f} min, "
                  f"left {(last - t0) / (k + 1) * (len(names) - k - 1) / 60:.0f} min", flush=True)


class Encoder:
    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(2e9 / torch.cuda.get_device_properties(0).total_memory)
        self.tok, self.device = AutoTokenizer.from_pretrained(MODEL), device
        self.m = AutoModel.from_pretrained(MODEL).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()

    @torch.no_grad()
    def __call__(self, ids, budget=8192):
        """Unit CLS embeddings of token lists, batched by length, at most `budget` tokens a batch."""
        order, out, i = sorted(range(len(ids)), key=lambda j: -len(ids[j])), np.zeros((len(ids), 768), np.float32), 0
        while i < len(order):
            L = len(ids[order[i]]) + 2
            b = order[i:i + max(1, budget // L)]
            x = torch.full((len(b), L), self.tok.pad_token_id)
            for r, j in enumerate(b):
                q = [self.tok.cls_token_id, *ids[j], self.tok.sep_token_id]
                x[r, :len(q)] = torch.tensor(q)
            x = x.to(self.device)
            h = self.m(input_ids=x, attention_mask=(x != self.tok.pad_token_id).long()).last_hidden_state[:, 0].float()
            out[b] = torch.nn.functional.normalize(h, dim=1).cpu().numpy()
            i += len(b)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nl", action="store_true", help="the non-legal held-out pool")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--snap", choices=["neg", "sent"])
    a = ap.parse_args()
    own, out_dir = (DIR / "nl_bge", DIR / "nl_bge_win") if a.nl else (DIR, DIR / "bge_win")
    base = out_dir
    anchors = "ct" if a.snap else ANCHORS
    if a.snap:
        out_dir = out_dir.with_name(f"{out_dir.name}_{a.snap}")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = a.tasks.split(",") if a.tasks else (DIR / ("nl_tasks.txt" if a.nl else "tasks.txt")).read_text().split()
    if a.trim:
        return trim_main(Encoder(a.device), names, base, a.snap)
    names = [n for n in names if not (out_dir / f"{n}.npz").exists()]
    enc, t0, last = Encoder(a.device), time.time(), 0.0
    for k, n in enumerate(names):
        d, ref = json.load(open(TEXTS / f"{n}.json")), np.load(own / f"{n}.npz")
        cached = np.concatenate([ref["xtr"], ref["xte"]]).astype(np.float32)
        ids = enc.tok(d["tr"] + d["te"], add_special_tokens=False, verbose=False)["input_ids"]
        assert len(ids) == len(cached)
        X = np.empty((len(ids), len(anchors), 4, 768), np.float16)
        X[:] = cached[:, None, None]
        if a.snap:
            with np.load(base / f"{n}.npz") as z:
                X[:] = z["X"][:, :2]
        moved = starts = 0
        todo = {}                                      # (row, range) → places; equal windows encoded once
        for r, t in enumerate(ids):
            toks = enc.tok.convert_ids_to_tokens(t) if a.snap else None
            for i, c in enumerate(anchors):
                for j, w in enumerate(SIZES):
                    s = span(len(t), w, c)
                    if a.snap:
                        q = (snap(toks, *s, w, a.snap), s[1])
                        starts, moved = starts + (s[0] > 0), moved + (q != s)
                        if q == s:
                            continue                   # as in bge_win/
                        s = q
                    if s != span(len(t), 510, "h"):
                        todo.setdefault((r, s), []).append((i, j))
        keys = list(todo)
        E = enc([ids[r][s[0]:s[1]] for r, s in keys])
        for (r, s), e in zip(keys, E):
            for i, j in todo[r, s]:
                X[r, i, j] = e
        full = [r for r in range(len(ids)) if len(ids[r]) <= 510][:8]     # our encoding against the cache
        cos = float((enc([ids[r] for r in full]) * cached[full]).sum(1).min()) if full else 1.0
        if a.snap:
            print(f"  {n}: {moved} of {starts} windows moved", flush=True)
        if cos < 0.999:
            raise RuntimeError(f"{n}: the cached embeddings are not reproduced (cosine {cos:.4f})")
        tmp = out_dir / f"{n}.tmp.npz"
        np.savez(tmp, X=X)
        tmp.rename(out_dir / f"{n}.npz")
        if time.time() - last >= 55 or k + 1 == len(names) or k < 3:
            last = time.time()
            print(f"[{time.strftime('%T')}] {k + 1}/{len(names)} {n}: {len(keys)} windows, cosine {cos:.5f}, "
                  f"{(last - t0) / 60:.1f} min, left {(last - t0) / (k + 1) * (len(names) - k - 1) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
