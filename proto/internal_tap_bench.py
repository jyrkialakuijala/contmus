"""Creative Experiment E: Zero-extra-pass internal signals inside multilingual-e5-large:
token-level max pooling (OR detector), token-level std pooling (spread), and middle layers L16/L20,
screened against me5l_L24 alone AND against base_4 = [BGE; e5; mpnet; me5l_L24; TF-IDF].
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python internal_tap_bench.py [--tasks A,B] [--report]
"""
import argparse
import json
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

OUT = HERE / "results" / "internal_tap_bench.json"
REPO = "intfloat/multilingual-e5-large"
TAPS = ("me5l_max", "me5l_std", "me5l_L16", "me5l_L20")


class InternalTapExtractor:
    def __init__(self, device="cuda"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(REPO)
        self.m = AutoModel.from_pretrained(REPO).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        self.device = device
        self.dim = self.m.config.hidden_size

    @torch.no_grad()
    def extract(self, seq, max_len=512, budget=8192):
        """One forward pass -> raw un-normalized (l24_max, l24_std, l16_mean, l20_mean)."""
        pre = ["query: " + s[:max_len * 8] for s in seq]
        raw = self.tok(pre, add_special_tokens=True, truncation=True, max_length=max_len,
                       verbose=False)["input_ids"]
        n, d = len(raw), self.dim
        out = {k: np.zeros((n, d), np.float32) for k in TAPS}
        order = sorted(range(n), key=lambda j: -len(raw[j]))
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 1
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
            hs = self.m(input_ids=inp_t, attention_mask=att_t, output_hidden_states=True).hidden_states
            mask = att_t[..., None].float()
            cnt = mask.sum(1).clamp(min=1.0)

            h24 = hs[-1].float()
            mu24 = (h24 * mask).sum(1) / cnt
            # Token max (masked pad positions to -1e4)
            mx24 = (h24 - 1e4 * (1.0 - mask)).max(1).values
            # Token std around document mean
            var24 = (((h24 - mu24[:, None, :]) ** 2) * mask).sum(1) / cnt
            sd24 = torch.sqrt(var24.clamp(min=1e-8))

            h16 = hs[16].float()
            h20 = hs[20].float()
            mu16 = (h16 * mask).sum(1) / cnt
            mu20 = (h20 * mask).sum(1) / cnt

            out["me5l_max"][b] = mx24.cpu().numpy()
            out["me5l_std"][b] = sd24.cpu().numpy()
            out["me5l_L16"][b] = mu16.cpu().numpy()
            out["me5l_L20"][b] = mu20.cpu().numpy()
            i += len(b)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)
    ext = InternalTapExtractor(dev)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()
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
        xl, xlt = load_enc("me5l")
        zf, zft = tfidf_features(tr_txt, te_txt, dev)

        b4, b4t = torch.cat([xb, xe, xm, xl, zf], 1), torch.cat([xbt, xet, xmt, xlt, zft], 1)

        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        task_res = {}
        for bname, bx, bxt in (("base_m", xl, xlt), ("base_4", b4, b4t)):
            W0, r0 = fit_svd(bx, y, t.K, M_mask)
            cv0, te0 = bits(held_out(W0[1:], bx, folds), y), bits(logits(W0[0], bxt), yt)
            j0 = int(cv0.argmin())
            task_res[bname] = [float(cv0[j0]), float(te0[j0]), j0, r0]

        taps = ext.extract(tr_txt + te_txt)
        for k in TAPS:
            z, zt = center_then_unit(taps[k], N, dev)
            task_res[f"{k}_onm"] = eval_block(xl, xlt, z, zt, y, yt, t.K, M_mask, folds, task_res["base_m"])
            task_res[f"{k}_on4"] = eval_block(b4, b4t, z, zt, y, yt, t.K, M_mask, folds, task_res["base_4"])

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n}: "
                  f"bm {task_res['base_m'][1]:.4f}  b4 {task_res['base_4'][1]:.4f}  "
                  f"max@4 {task_res['me5l_max_on4']['cv'][1]:.4f}  "
                  f"std@4 {task_res['me5l_std_on4']['cv'][1]:.4f}  "
                  f"L16@4 {task_res['me5l_L16_on4']['cv'][1]:.4f}  "
                  f"L20@4 {task_res['me5l_L20_on4']['cv'][1]:.4f}  {(last - t0) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base_m": r["base_m"][1], "base_4": r["base_4"][1]}
        for k in TAPS:
            for tag in ("onm", "on4"):
                for sub in ("cv", "b=0.5", "b=1.0"):
                    q[f"{k}_{tag}:{sub}"] = r[f"{k}_{tag}"][sub][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks: base_m (me5l L24) {np.mean([r['base_m'] for r in R.values()]):.4f}, "
          f"base_4 ([BGE;e5;mpnet;me5l;TFIDF]) {np.mean([r['base_4'] for r in R.values()]):.4f}")
    for tag, base in (("onm", "base_m"), ("on4", "base_4")):
        print(f"\n=== Added to {base} ===")
        for k in TAPS:
            for sub in ("cv", "b=0.5"):
                line(f"  {k}_{tag}:{sub} − {base}", paired(R, f"{k}_{tag}:{sub}", base))
                line("    without Diversity", paired(R, f"{k}_{tag}:{sub}", base, no))


if __name__ == "__main__":
    main()
