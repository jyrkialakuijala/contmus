"""Screening bench for text-perturbation ideas (707, 708, 709) on BGE split 0.
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python text_perturb_bench.py [--tasks A,B] [--dry] [--report]

707  db / db_fresh     De Bruijn entity coreference vs fresh-index anonymization control
708  ord / drop_diff   Order commutator (3 word shuffles) vs 20% word-dropout control
709  neg_odd / fill_odd  Negation parity (odd & even) vs neutral-filler control
"""
import argparse
import json
import re
import time

import numpy as np
import torch

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE, Encoder
from ideas_x import texts
from prior_bench import bits, fit, held_out, logits
from sentence_weights import stratified

BETAS = (0.0, 0.25, 0.5, 1.0)
OUT = HERE / "results" / "text_perturb_bench.json"

# --- 707: De Bruijn text ---

STOP_CAP = set("""
I A An The This That These Those There Here It Its He She They We You My Your His Her Our Their
Who Whom Whose Which What Where When Why How If In On At By For From To Of With Without Under Over
After Before During Between Among Through Into Onto Upon About Above Below Against Across Along Around
Behind Beside Beyond Near Off Out Since Until Unless While Although Though Because Whereas Whether
However Therefore Thus Hence Moreover Furthermore Nevertheless Nonetheless Meanwhile Instead Otherwise
Also Still Yet Just Only Even Already Always Never Often Sometimes Usually Perhaps Maybe Indeed
And Or Nor But So For Either Neither Both Each Every Some Any No Not None All Most Many Much More
Few Several Other Another Such Same Own Very Too As Than Like
One Two Three Four Five Six Seven Eight Nine Ten First Second Third Last Next New Old Good Bad Great
Yes No True False Ok Okay Please Thank Thanks Dear Hello Hi
Is Are Was Were Be Been Being Do Does Did Have Has Had Can Could May Might Must Shall Should Will Would
Section Article Clause Paragraph Subsection Exhibit Schedule Appendix Annex Title Chapter Part
Agreement Contract Party Parties Plaintiff Defendant Appellant Appellee Petitioner Respondent Court
Judge Justice Jury Law Act Rule Code Statute Regulation Order Amendment Notice Claim Action Case
Motion Brief Opinion Judgment Verdict Appeal Trial Hearing Issue Question Answer Fact Facts Summary
Background Context Introduction Conclusion Discussion Analysis Holding Reasoning Result Standard
Location Short Longer Version Update Edit Note
January February March April May June July August September October November December
Monday Tuesday Wednesday Thursday Friday Saturday Sunday
""".split())

URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
MONEY_RE = re.compile(r"[$£€]\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand|M|B|K)\b)?")
DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}"
    r"(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"
)
# Capitalized single or multi-word spans (allowing internal connectors like "of", "&", "-", "'s" handled outside)
CAP_RE = re.compile(
    r"\b[A-Z][a-zA-Z]{1,}(?:[.\-][A-Z][a-zA-Z]*)*(?:\s+(?:(?:of|the|and|for|&|de|van|von)\s+)?[A-Z][a-zA-Z]{1,}(?:[.\-][A-Z][a-zA-Z]*)*)*\b"
)
DB_RE = re.compile(f"(?P<U>{URL_RE.pattern})|(?P<M>{MONEY_RE.pattern})|(?P<D>{DATE_RE.pattern})|(?P<E>{CAP_RE.pattern})")


def debruijn_pair(text):
    """Return (debruijn_text, fresh_index_control_text) for one document."""
    seen, counts, fresh = {}, {"U": 0, "M": 0, "D": 0, "E": 0}, {"U": 0, "M": 0, "D": 0, "E": 0}
    out_db, out_fr = [], []
    pos = 0
    for m in DB_RE.finditer(text):
        kind = m.lastgroup
        start, end = m.start(), m.end()
        span = m.group(0)
        if kind == "E":
            # Strip leading stop-words (e.g. "The Confidential Information" -> "The " + "Confidential Information")
            while True:
                p = re.match(r"^([A-Za-z]+)\s+", span)
                if p and p.group(1) in STOP_CAP:
                    start += len(p.group(0))
                    span = span[len(p.group(0)):]
                else:
                    break
            words = span.split()
            if not words:
                continue
            if len(words) == 1 and (words[0] in STOP_CAP or (words[0].isupper() and len(words[0]) <= 2)):
                continue
            if all(w in STOP_CAP for w in words):
                continue
        key = (kind, re.sub(r"\s+", " ", span.strip().lower()))
        if key not in seen:
            counts[kind] += 1
            seen[key] = f"{kind}{counts[kind]}"
        fresh[kind] += 1
        out_db.append(text[pos:start] + seen[key])
        out_fr.append(text[pos:start] + f"{kind}{fresh[kind]}")
        pos = end
    out_db.append(text[pos:])
    out_fr.append(text[pos:])
    return "".join(out_db), "".join(out_fr)


# --- 708: Order commutator & dropout control ---

def word_shuffles(text, seeds=(11, 23, 37)):
    w = text.split()
    if len(w) <= 1:
        return [text] * len(seeds)
    out = []
    for s in seeds:
        p = np.random.default_rng(s + len(w)).permutation(len(w))
        out.append(" ".join(w[i] for i in p))
    return out


def word_dropouts(text, rate=0.2, seeds=(11, 23, 37)):
    w = text.split()
    if len(w) <= 2:
        return [text] * len(seeds)
    out = []
    for s in seeds:
        keep = np.random.default_rng(s + 1000 + len(w)).random(len(w)) >= rate
        if not keep.any():
            keep[0] = True
        out.append(" ".join(tok for tok, k in zip(w, keep) if k))
    return out


# --- 709: Negation parity & filler control ---

NEG_MAP = {
    "cannot": "can", "can't": "can", "won't": "will", "shan't": "shall",
    "don't": "do", "doesn't": "does", "didn't": "did",
    "isn't": "is", "aren't": "are", "wasn't": "was", "weren't": "were",
    "hasn't": "has", "haven't": "have", "hadn't": "had",
    "wouldn't": "would", "couldn't": "could", "shouldn't": "should", "mustn't": "must",
    "without": "with", "with": "without",
    "never": "always", "always": "never",
    "neither": "either", "either": "neither",
    "nor": "or",
    "prohibited": "permitted", "permitted": "prohibited",
    "excluded": "included", "included": "excluded",
    "unlawful": "lawful", "lawful": "unlawful",
    "invalid": "valid", "valid": "invalid",
    "unreasonable": "reasonable", "reasonable": "unreasonable",
}
AUX = r"(?:shall|may|must|will|would|can|could|should|is|are|was|were|do|does|did|has|have|had)"
NEG_RE = re.compile(
    r"\b(?:"
    + r"(?P<auxnot>" + AUX + r")\s+not\b|"
    + r"(?P<lex>" + "|".join(re.escape(k) for k in sorted(NEG_MAP, key=len, reverse=True)) + r")\b|"
    + r"(?P<aux>" + AUX + r")\b|"
    + r"(?P<no>no)\s+(?=[a-zA-Z]{2,})"
    + r")",
    re.IGNORECASE,
)


def _match_case(src, dst):
    if src.isupper():
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def negation_pair(text):
    """Return (negation_flipped_text, neutral_filler_control_text) at the exact same positions."""
    out_neg, out_fill = [], []
    pos = 0
    for m in NEG_RE.finditer(text):
        span = m.group(0)
        low = span.lower()
        if m.group("auxnot"):
            rep = m.group("auxnot")
        elif m.group("lex"):
            rep = _match_case(span, NEG_MAP[low])
        elif m.group("aux"):
            rep = span + (" NOT" if span.isupper() else " not")
        else:  # "no" before a word
            rep = _match_case(span, "any")
        # Filler control: insert "generally" after the matched span (or strip it if present)
        fill = span + (" GENERALLY" if span.isupper() else " generally")
        out_neg.append(text[pos:m.start()] + rep)
        out_fill.append(text[pos:m.start()] + fill)
        pos = m.end()
    out_neg.append(text[pos:])
    out_fill.append(text[pos:])
    return "".join(out_neg), "".join(out_fill)


def encode_texts(enc, seq):
    """Encode a list of strings with deduplication and truncation to 510 tokens."""
    uniq = {}
    ix = [uniq.setdefault(s, len(uniq)) for s in seq]
    u = list(uniq)
    ids = [q[:510] for q in enc.tok(u, add_special_tokens=False, verbose=False)["input_ids"]]
    E = enc(ids, budget=8192)
    return E[ix]


def unit_or_zero(V):
    """Row-normalize V (n, d); leave near-zero rows at 0."""
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return np.where(n > 1e-5, V / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def dry_run():
    for name in ("Diversity1LegalBenchClassification", "ContractNLINoLicensingLegalBenchClassification",
                 "CUADNonCompeteLegalBenchClassification", "ImdbClassification.v2"):
        d = json.load(open(HERE / "cache/mteb_texts" / f"{name}.json"))
        s = d["tr"][0][:320]
        db, fr = debruijn_pair(s)
        ng, fl = negation_pair(s)
        print(f"\n=== {name} ===")
        print("ORIG:", s)
        print("DB  :", db)
        print("FRSH:", fr)
        print("NEG :", ng)
        print("FILL:", fl)


def eval_block(x, xt, z, zt, y, yt, K, M, folds):
    """Evaluate z alone and [x; β·z] for β ∈ BETAS; return dict of [cv, test, choice, res]."""
    out = {}
    # z alone
    W, r = fit(z, y, K, M)
    cv, te = bits(held_out(W[1:], z, folds), y), bits(logits(W[0], zt), yt)
    j = int(cv.argmin())
    out["alone"] = [float(cv[j]), float(te[j]), j, r]
    # [x; β·z] for β > 0 (β = 0 is base, passed in by caller)
    best_cv, best_te, best_b, max_r = None, None, None, r
    for b in BETAS[1:]:
        a, at = torch.cat([x, b * z], 1), torch.cat([xt, b * zt], 1)
        W, r = fit(a, y, K, M)
        max_r = max(max_r, r)
        cv, te = bits(held_out(W[1:], a, folds), y), bits(logits(W[0], at), yt)
        j = int(cv.argmin())
        out[f"b={b}"] = [float(cv[j]), float(te[j]), j, r]
        if best_cv is None or float(cv[j]) < best_cv:
            best_cv, best_te, best_b = float(cv[j]), float(te[j]), b
    out["best_pos"] = [best_cv, best_te, best_b, max_r]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.dry:
        return dry_run()
    if a.report:
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    enc = Encoder(dev)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()
    todo = [n for n in names if n not in res]
    t0, last = time.time(), 0.0
    for i, n in enumerate(todo):
        t = ideas.Task(n, 0)
        if t.K < 2:
            continue
        ts, tv, tt = texts(t)
        all_t = list(ts) + list(tv) + list(tt)
        N = len(ts) + len(tv)

        # Build all transformed texts
        db_t, fr_t = zip(*(debruijn_pair(s) for s in all_t))
        ng_t, fl_t = zip(*(negation_pair(s) for s in all_t))
        sh_t = [s for txt in all_t for s in word_shuffles(txt)]
        dr_t = [s for txt in all_t for s in word_dropouts(txt)]

        # Encode in one deduplicated call per task so fp16 noise cancels in differences
        M_n = len(all_t)
        packed = [*all_t, *db_t, *fr_t, *ng_t, *fl_t, *sh_t, *dr_t]
        E = encode_texts(enc, packed)
        e_orig = E[0:M_n]
        e_db = E[M_n:2 * M_n]
        e_fr = E[2 * M_n:3 * M_n]
        e_ng = E[3 * M_n:4 * M_n]
        e_fl = E[4 * M_n:5 * M_n]
        e_sh = unit_or_zero(E[5 * M_n:8 * M_n].reshape(M_n, 3, 768).mean(1))
        e_dr = unit_or_zero(E[8 * M_n:11 * M_n].reshape(M_n, 3, 768).mean(1))

        blocks = {
            "db": e_db,
            "db_fresh": e_fr,
            "ord": unit_or_zero(e_orig - e_sh),
            "shuf": e_sh,
            "drop_diff": unit_or_zero(e_orig - e_dr),
            "neg_odd": unit_or_zero(e_orig - e_ng),
            "neg_even": unit_or_zero(e_orig + e_ng),
            "fill_odd": unit_or_zero(e_orig - e_fl),
        }

        x = torch.cat([t.xs, t.xv]).float().to(dev)
        xt = t.xt.float().to(dev)
        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        mu = x.mean(0)
        x, xt = x - mu, xt - mu
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        M = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])

        # Base ridge on BGE
        W0, r0 = fit(x, y, t.K, M)
        cv0, te0 = bits(held_out(W0[1:], x, folds), y), bits(logits(W0[0], xt), yt)
        j0 = int(cv0.argmin())
        task_res = {"base": [float(cv0[j0]), float(te0[j0]), j0, r0]}

        for k, Z in blocks.items():
            Zt = torch.as_tensor(Z, dtype=torch.float32, device=dev)
            z, zt = Zt[:N], Zt[N:]
            zm = z.mean(0)
            z, zt = z - zm, zt - zm
            task_res[k] = eval_block(x, xt, z, zt, y, yt, t.K, M, folds)
            # Also store CV selection over β ∈ {0, 0.25, 0.5, 1.0}
            bp = task_res[k]["best_pos"]
            if bp[0] < task_res["base"][0]:
                task_res[k]["cv"] = bp
            else:
                task_res[k]["cv"] = [task_res["base"][0], task_res["base"][1], 0.0, bp[3]]

        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n} (N={N}, K={t.K}): "
                  f"base {task_res['base'][1]:.4f}  db {task_res['db']['cv'][1]:.4f}  "
                  f"ord {task_res['ord']['cv'][1]:.4f}  neg {task_res['neg_odd']['cv'][1]:.4f}  "
                  f"{(last - t0) / 60:.1f} min, left {(last - t0) / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
                  flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    max_r = 0.0
    for n, r in res.items():
        q = R[n] = {"base": r["base"][1]}
        max_r = max(max_r, r["base"][3])
        for k, v in r.items():
            if k == "base":
                continue
            for sub in ("cv", "b=0.5", "b=1.0", "alone"):
                q[f"{k}:{sub}"] = v[sub][1]
                max_r = max(max_r, v[sub][3])
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks, base BGE LR {np.mean([r['base'] for r in R.values()]):.4f} bits, max residual {max_r:.1e}")
    for k in ("db", "db_fresh", "ord", "shuf", "drop_diff", "neg_odd", "neg_even", "fill_odd"):
        print(f"\n--- {k} ---")
        for sub in ("cv", "b=0.5", "b=1.0"):
            line(f"  {k}:{sub} − base", paired(R, f"{k}:{sub}", "base"))
            line("    without Diversity", paired(R, f"{k}:{sub}", "base", no))
    print("\n--- Paired vs Controls (CV, without Diversity) ---")
    for a, b in (("db:cv", "db_fresh:cv"), ("ord:cv", "drop_diff:cv"), ("neg_odd:cv", "fill_odd:cv")):
        line(f"  {a} − {b}", paired(R, a, b))
        line("    without Diversity", paired(R, a, b, no))


if __name__ == "__main__":
    main()
