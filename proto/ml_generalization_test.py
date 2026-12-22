"""Creative Experiment I: Virgin Multilingual Generalization Test (43 tasks, 8 languages: en, de, fi, zh, ja, sw, ar, ru).
Zero hyperparameter tuning — applies exact fixed β = 0.5 discovered on English.
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python ml_generalization_test.py [--report]
"""
import argparse
import glob
import json
import math
import pathlib
import time

import numpy as np
import scipy.sparse as sp
import torch

from embed_windows import DIR, HERE, TEXTS
from gpt2_cov_bench import center_then_unit
from joint_screen_bench import fit_svd, tfidf_features
from prior_bench import bits, held_out, logits
from sentence_weights import stratified

OUT = HERE / "results" / "ml_generalization_test.json"


def _extract_model(repo, prefix, mid_layer, seqs_by_task, max_len=512, budget=8192, with_sparse=False):
    """Run one single forward pass per task for `repo`, returning {task: {end, mid, [sparse_csr]}}."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModel.from_pretrained(repo).cuda().half().eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
    dim = m.config.hidden_size
    sp_w = sp_b = None
    special = set()
    if with_sparse:
        snaps = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--BAAI--bge-m3/snapshots/*/sparse_linear.pt"))
        sd = torch.load(snaps[0], map_location="cuda", weights_only=True)
        sp_w, sp_b = sd["weight"].float().squeeze(0), sd["bias"].float().squeeze(0)
        special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, tok.unk_token_id}
    pooling = "cls" if "bge-m3" in repo else "mean"
    out = {}
    t0 = time.time()
    names = sorted(seqs_by_task)
    for ti, n in enumerate(names):
        seq = [prefix + s[:max_len * 8] for s in seqs_by_task[n]]
        raw = tok(seq, add_special_tokens=True, truncation=True, max_length=max_len, verbose=False)["input_ids"]
        nt = len(raw)
        end_arr = np.zeros((nt, dim), np.float32)
        mid_arr = np.zeros((nt, dim), np.float32)
        rows, cols, vals = [], [], []
        order = sorted(range(nt), key=lambda j: -len(raw[j]))
        i = 0
        with torch.no_grad():
            while i < nt:
                L = len(raw[order[i]])
                bs = max(1, min(48, budget // max(L, 1)))
                b = order[i:i + bs]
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
                h_end = hs[-1].float()
                h_mid = hs[mid_layer].float()
                e_end = h_end[:, 0] if pooling == "cls" else (h_end * mask).sum(1) / cnt
                e_end = torch.nn.functional.normalize(e_end, dim=1)
                e_mid = (h_mid * mask).sum(1) / cnt  # raw for center_then_unit
                end_arr[b] = e_end.cpu().numpy()
                mid_arr[b] = e_mid.cpu().numpy()
                if with_sparse:
                    tw = torch.relu(h_end @ sp_w + sp_b).cpu().numpy()
                    for r, j in enumerate(b):
                        q = raw[j]
                        acc = {}
                        for pos, tid in enumerate(q):
                            if tid in special:
                                continue
                            v = float(tw[r, pos])
                            if v > 0.0 and v > acc.get(tid, 0.0):
                                acc[tid] = v
                        if acc:
                            inv = 1.0 / max(float(np.sqrt(sum(v * v for v in acc.values()))), 1e-12)
                            for tid, v in acc.items():
                                rows.append(j)
                                cols.append(tid)
                                vals.append(v * inv)
                i += len(b)
        entry = {"end": end_arr, "mid": mid_arr}
        if with_sparse:
            entry["csr"] = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(nt, m.config.vocab_size))
        out[n] = entry
        if (ti + 1) % 15 == 0 or ti + 1 == len(names):
            print(f"  [{time.strftime('%T')}] {repo} {ti + 1}/{len(names)} ({n}) {(time.time() - t0) / 60:.1f} min", flush=True)
    del m
    torch.cuda.empty_cache()
    return out


def sparse_kpca(S_tr, S_te, dev):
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
    names = sorted(set((DIR / "ml_me5l" / "tasks.txt").read_text().split()))
    print(f"Virgin multilingual test: {len(names)} unique tasks", flush=True)

    seqs_by_task = {}
    meta = {}
    for n in names:
        d = json.load(open(TEXTS / f"{n}.json"))
        z = np.load(DIR / "ml_me5l" / f"{n}.npz")
        seqs_by_task[n] = d["tr"] + d["te"]
        meta[n] = (len(d["tr"]), z["ytr"], z["yte"], d.get("lang", n.rsplit("_", 1)[-1]))

    me5l_d = _extract_model("intfloat/multilingual-e5-large", "query: ", 16, seqs_by_task, max_len=512, with_sparse=False)
    m3_d = _extract_model("BAAI/bge-m3", "", 16, seqs_by_task, max_len=2048, with_sparse=True)

    res = {}
    t0 = time.time()
    for ti, n in enumerate(names):
        N, ytr, yte, lang = meta[n]
        K = int(max(ytr.max(), yte.max())) + 1
        d_txt = json.load(open(TEXTS / f"{n}.json"))
        tr_txt, te_txt = d_txt["tr"], d_txt["te"]

        def prep_unit(arr):
            x = torch.as_tensor(arr[:N], dtype=torch.float32, device=dev)
            xt = torch.as_tensor(arr[N:], dtype=torch.float32, device=dev)
            mu = x.mean(0)
            return x - mu, xt - mu

        xl, xlt = prep_unit(me5l_d[n]["end"])
        xl16, xl16t = center_then_unit(me5l_d[n]["mid"], N, dev)
        xm3, xm3t = prep_unit(m3_d[n]["end"])
        xm3_16, xm3_16t = center_then_unit(m3_d[n]["mid"], N, dev)
        zf, zft = tfidf_features(tr_txt, te_txt, dev)
        S = m3_d[n]["csr"]
        zs, zst = sparse_kpca(S[:N], S[N:], dev)

        y = torch.as_tensor(ytr, dtype=torch.long, device=dev)
        yt = torch.as_tensor(yte, dtype=torch.long, device=dev)
        folds = torch.as_tensor(stratified(ytr), device=dev)
        F = int(folds.max()) + 1
        M_mask = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        def fit_eval(a_tr, a_te):
            W, r = fit_svd(a_tr, y, K, M_mask)
            cv, te = bits(held_out(W[1:], a_tr, folds), y), bits(logits(W[0], a_te), yt)
            j = int(cv.argmin())
            return float(te[j])

        cat = lambda *pairs: (torch.cat([p[0] for p in pairs], 1), torch.cat([p[1] for p in pairs], 1))
        sc = lambda p, s: (s * p[0], s * p[1])

        res[n] = {
            "lang": lang, "K": K, "N": N,
            "tfidf": fit_eval(zf, zft),
            "m3_sparse": fit_eval(zs, zst),
            "both_lex": fit_eval(*cat((zf, zft), (zs, zst))),
            "me5l": fit_eval(xl, xlt),
            "me5l_tap": fit_eval(*cat((xl, xlt), sc((xl16, xl16t), 0.5))),
            "bgem3": fit_eval(xm3, xm3t),
            "bgem3_tap": fit_eval(*cat((xm3, xm3t), sc((xm3_16, xm3_16t), 0.5))),
            "bgem3_sp": fit_eval(*cat((xm3, xm3t), (zs, zst))),
            "bgem3_tap_sp": fit_eval(*cat((xm3, xm3t), sc((xm3_16, xm3_16t), 0.5), (zs, zst))),
            "pair_base": fit_eval(*cat((xm3, xm3t), (xl, xlt), (zf, zft))),
            "pair_tap": fit_eval(*cat((xm3, xm3t), (xl, xlt), sc((xl16, xl16t), 0.5), (zf, zft))),
            "pair_tap_sp": fit_eval(*cat((xm3, xm3t), (xl, xlt), sc((xl16, xl16t), 0.5), sc((zs, zst), 0.5), (zf, zft))),
            "pair_both_tap_sp": fit_eval(*cat((xm3, xm3t), sc((xm3_16, xm3_16t), 0.5), (xl, xlt), sc((xl16, xl16t), 0.5), sc((zs, zst), 0.5), (zf, zft))),
        }
        if (ti + 1) % 10 == 0 or ti + 1 == len(names):
            print(f"  [{time.strftime('%T')}] scored {ti + 1}/{len(names)} ({n}) {(time.time() - t0) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    report(res)


def paired_ml(R, a, b, keep=None):
    T = [t for t in R if keep is None or keep(t)]
    x = np.array([R[t][a] - R[t][b] for t in T])
    # Cluster SE by base task name (strip _lang suffix)
    g = np.array([t.rsplit("_", 1)[0] for t in T])
    G = len(set(g))
    se = float("nan") if G < 2 else math.sqrt(G / (G - 1) * sum((x[g == f] - x.mean()).sum() ** 2 for f in set(g))) / len(x)
    up, n = int((x < -1e-6).sum()), int((np.abs(x) > 1e-6).sum())
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(up, n - up), n + 1)) / 2 ** n)
    return x.mean(), se, up, len(x), p


def pline(label, q):
    print(f"{label:38s}{q[0]:+.4f} ± {q[1]:.4f}  better {q[2]}/{q[3]}  p = {q[4]:.2g}")


def report(res):
    non_en = lambda t: res[t]["lang"] != "en"
    keys = ("tfidf", "m3_sparse", "both_lex", "me5l", "me5l_tap", "bgem3", "bgem3_tap",
            "bgem3_sp", "bgem3_tap_sp", "pair_base", "pair_tap", "pair_tap_sp", "pair_both_tap_sp")
    print(f"\n=== Virgin Multilingual Test ({len(res)} tasks, {sum(non_en(t) for t in res)} non-English) ===")
    print("Means (all / non-en):")
    for k in keys:
        ma = np.mean([r[k] for r in res.values()])
        mn = np.mean([r[k] for t, r in res.items() if non_en(t)])
        print(f"  {k:18s}  all {ma:.4f}   non-en {mn:.4f}")
    print("\n--- Paired tests (all 43 / non-English 37, SE clustered by task) ---")
    for a, b in (
        ("me5l_tap", "me5l"),
        ("bgem3_tap", "bgem3"),
        ("m3_sparse", "tfidf"),
        ("both_lex", "tfidf"),
        ("bgem3_sp", "bgem3"),
        ("bgem3_tap_sp", "bgem3"),
        ("pair_tap", "pair_base"),
        ("pair_tap_sp", "pair_base"),
        ("pair_tap_sp", "pair_tap"),
        ("pair_both_tap_sp", "pair_base"),
    ):
        pline(f"  {a} − {b} (all)", paired_ml(res, a, b))
        pline(f"    non-English only", paired_ml(res, a, b, non_en))

    print("\n--- Per-language breakdown (pair_tap_sp − pair_base, me5l_tap − me5l, m3_sparse − tfidf) ---")
    for lg in sorted({r["lang"] for r in res.values()}):
        ts = [t for t in res if res[t]["lang"] == lg]
        d_tap = np.mean([res[t]["me5l_tap"] - res[t]["me5l"] for t in ts])
        d_m3t = np.mean([res[t]["bgem3_tap"] - res[t]["bgem3"] for t in ts])
        d_sp = np.mean([res[t]["m3_sparse"] - res[t]["tfidf"] for t in ts])
        d_p = np.mean([res[t]["pair_tap_sp"] - res[t]["pair_base"] for t in ts])
        w_p = sum(res[t]["pair_tap_sp"] < res[t]["pair_base"] - 1e-6 for t in ts)
        print(f"  {lg:4s} ({len(ts):2d})  me5l_L16 {d_tap:+.4f}  m3_L16 {d_m3t:+.4f}  sp-tfidf {d_sp:+.4f}  pair_tap_sp-base {d_p:+.4f} ({w_p}/{len(ts)})")


if __name__ == "__main__":
    main()
