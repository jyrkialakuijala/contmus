"""Summarize idea runs against the reference and rewrite research/idea_trials.md.

Methodology upgrades (2026-12-16):
- Pure Python stdlib (no numpy/scipy required to regenerate tables).
- Never treats BGE + MiniLM on the same 100 tasks as 200 independent observations:
  * Reports BGE (n=100) and MiniLM (n=100) separately with family-clustered SEs
    (clustering across the 12 task families so 23 CUAD + 15 Wiki chemistry tasks
    do not artificially deflate SEs) and macro-averaged family means.
  * When summarizing across both encoders, averages BGE and MiniLM per task first
    (n <= 100 paired tasks) before computing family-clustered SE and sign-test p.
- Separates results into explicit operating tracks:
  * Track A: Inductive, same encoder (core statistical improvements)
  * Track B: Transductive (uses unlabeled test inputs t.xt)
  * Track C: Extra perception / multi-encoder / text-level banks
  * Track D: External baselines & fairness controls
  * Screened out on MiniLM (BGE skipped) — kept separate from two-encoder means.

    python3 ideas_summary.py            # all ideas with results; rewrites research/idea_trials.md
    python3 ideas_summary.py 278        # one idea, with per-encoder & per-family detail
"""
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).parent
RES = HERE / "results" / "ideas"
LOWC = HERE / "results" / "sslr" / "mteb_lowc"
DOC = HERE.parent / "research"

FAMILIES = [("Diversity", "legal: Diversity"), ("SCDBP", "legal: SCDBP/SCDD"),
            ("SCDD", "legal: SCDBP/SCDD"), ("ContractNLI", "legal: ContractNLI"),
            ("CUAD", "legal: CUAD"), ("OPP115", "legal: OPP115"),
            ("LearnedHands", "legal: LearnedHands"), ("LegalBench", "legal: other"),
            ("Wikipedia", "topic: Wikipedia chemistry"), ("Arxiv", "topic: other"),
            ("News", "topic: other"), ("DBpedia", "topic: other"), ("TweetTopic", "topic: other"),
            ("Yahoo", "topic: other"), ("Patent", "topic: other"), ("Toxic", "toxicity"),
            ("Frenk", "toxicity"), ("Emotion", "sentiment/emotion"),
            ("Sentiment", "sentiment/emotion"), ("Imdb", "sentiment/emotion"),
            ("Amazon", "sentiment/emotion"), ("Yelp", "sentiment/emotion"),
            ("Poem", "sentiment/emotion"), ("Financial", "sentiment/emotion")]


def family(task):
    return next((v for k, v in FAMILIES if k in task), "other")


def sign_p(k, n):
    """Two-sided exact binomial sign test."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n))


# Ideas that refit the reference's chosen setting alone are compared against idea 9999.
VARIANT = {"132": "1320", "133": "1330"}
REF = {132: 9999, 133: 9999, 9999: None, 0: None}

# Track assignments (default = "A": inductive, same encoder).
TRACK_B = {"232", "233", "234", "330", "502", "503", "504", "505", "506"}
TRACK_C = {"93", "94", "95", "99", "241", "242", "263", "269", "270",
           "500", "501", "507", "508", "616", "617"}
TRACK_D = {"299", "321", "3210", "3211", "324", "325", "3250", "326", "327", "3270",
           "328", "329", "331", "332", "3320", "333", "334", "338", "3380", "339",
           "340", "3400", "721", "7210"}

# Annotations for methodological transparency.
NESTS_REF = {"54", "61", "62", "68", "71", "72", "78", "80", "278", "720", "722", "723",
             "325", "3250", "505", "506", "508", "601", "602", "605", "606", "607",
             "608", "610", "611", "612", "613", "6020", "6050", "615", "6151", "6152", "6153", "6154", "616", "617"}
ZERO_FIT_CACHE = {"68", "71", "72", "78", "80", "143", "720", "721", "722", "723"}

# Post-hoc, combo, and BMA ideas not listed in the original 1..400 idea_priors.tsv.
EXTRA_TITLES = {
    "500": "Combo: 269 + char n-grams (95)",
    "501": "Combo: 500 + MaxSim tokens (270)",
    "502": "Combo: 501 + label spreading (234)",
    "503": "Combo: 93 + 95 + 270 + 234 (own LR)",
    "504": "Combo: 503 with per-bank penalty",
    "505": "Combo: full-grid portfolio BMA (LR + 7 banks)",
    "506": "Combo: full-grid all-BMA (504 own/cat + LR + 278)",
    "507": "Combo: inductive 93 + 95 + 270 (per-bank penalty)",
    "508": "Combo: inductive full-grid portfolio BMA (no 234)",
    "600": "Exact hyperplane + convex Sobolev smooth c (‖θ‖² + γ₂‖D₂c‖²)",
    "601": "LR-backed hierarchical Dirichlet / continuous PPM (zero gate params)",
    "602": "Active-subspace fractional + shrunk within-class (Σ_W) whitening",
    "603": "Out-of-fold W-subspace memory bank (zero extra metric params)",
    "604": "Strictly inductive Nyström resolvent / multi-hop diffusion bank",
    "605": "Full-data convex Sobolev SSLR + LR exact ALO full-grid BMA",
    "606": "Scale-dependent whitening SSLR (total Σ, ε_j ∝ (τ_j/τ*)²)",
    "607": "Scale-dependent whitening SSLR (within-class Σ_W, ε_j ∝ (τ_j/τ*)²)",
    "608": "Coifman–Lafon α-anisotropic normalization + Sinkhorn bistochastic kernel",
    "609": "Entropy-Matched (N_eff) Universal Scale-Space Ladder (0 learned params)",
    "610": "Pullback Fisher–Rao Metric Bank (5-fold OOF LR arc-length)",
    "611": "Tweedie Denoising Residual Bank (x - x̂(τ) local manifold deviations)",
    "612": "Tempered q-Logarithm (α-geodesic / Tsallis ln_q) Readings",
    "613": "Poincaré Hyperbolic Bank (ℍ^d_c) + Gromov δ-hyperbolicity",
    "614": "Unsupervised 2-step Forman–Ricci Flow Inductive Diffusion Bank",
    "615": "Track A Champion: CV5 full-data 4-family BMA (Dense+LR+Σ_W+Total-Σ)",
    "6151": "Track A: CV5 full-data 4-family BMA w/ per-level scale-dep whitening + whitened W",
    "6152": "Track A: 615 w/ Pseudo-BMA+ Bayesian Bootstrap + M-open Dirichlet Stacking",
    "6153": "Track A Champion v2: CV5 full-data BMA (615 + q=0.85 + Ricci diffusion + dilution prior)",
    "6154": "Track A Champion v3: 6153 + Coifman–Lafon α=1 (608) + Tweedie residual bank (611)",
    "617": "Track C union: 6153 + char 3–5-gram bank (616) in one CV5 full-data BMA",
    "616": "Track C 80/20 Production Stack: CV5 full-data BMA (615 + q=0.85 + CPU char n-grams 95)",
    "6020": "Active-subspace Σ/Σ_W whitening + LR exact full-grid BMA",
    "6050": "Exact stratified 5-fold CV full-data Sobolev SSLR + LR BMA",
    "720": "Exact full-grid BMA (96 SSLR + 21 LR, τ=1)",
    "721": "Full-grid LR-BMA (21 LR candidates, fairness control)",
    "7210": "CV5 full-data plain LR-BMA (zero scale space, Track D fairness control for 615)",
    "722": "Exact half-grid BMA (48 SSLR a=0.003 + 21 LR)",
    "723": "Jeffreys 1D mixture BMA (SSLR-BMA + LR-BMA)",
    "1320": "Batched refit on stored + val (1000 examples)",
    "1330": "Batched refit with val in memory",
    "3210": "Plain LR (fine C grid)",
    "3211": "HistGBT full-grid BMA",
    "3250": "kNN-LR mixture full-grid BMA",
    "3270": "RBF SVM full-grid BMA",
    "3320": "MLP + dropout full-grid BMA",
    "3380": "Bayesian LR full-grid BMA",
    "3400": "Bagged LR full-grid BMA",
}


def track_of(idea_id):
    if idea_id in TRACK_D:
        return "D"
    if idea_id in TRACK_B:
        return "B"
    if idea_id in TRACK_C:
        return "C"
    return "A"


def load(i):
    """Rows (enc, task, split, Δ vs reference, Δ vs LR, reference bits) for idea i."""
    out = []
    ref_idea = REF.get(int(i), 0)
    d_dir = RES / str(i)
    if not d_dir.exists():
        return out
    for f in sorted(d_dir.glob("*.json")):
        d = json.load(open(f))
        enc, task = f.stem.split("__")
        task, split = task.rsplit("_s", 1)
        if not (LOWC / enc / f"{task}_s{split}.json").exists():
            continue                     # other encoders and domains: summarized by analyses.py
        ref = json.load(open(LOWC / enc / f"{task}_s{split}.json"))["res"]
        r16 = ref["LR + 16 levels, shared c"][0][0]
        lr = ref["logistic regression"][0][0]
        if ref_idea is not None:
            g = RES / str(ref_idea) / f.name
            if not g.exists():
                continue
            r16 = json.load(open(g))["bits"]
        out.append((enc, task, int(split), d["bits"] - r16, d["bits"] - lr, r16))
    return out


def cluster_stats(task_deltas, task_refs=None):
    """Stats over distinct tasks [(task, delta), ...]:
    - mean: unweighted task mean
    - se: naive i.i.d. SE
    - cse: family-clustered SE (Liang-Zeger over the M task families)
    - macro: equal-weighted mean over the M task families
    - wins, losses, p: exact two-sided sign test over tasks
    """
    n = len(task_deltas)
    if not n:
        return None
    vals = [d for _, d in task_deltas]
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    se = math.sqrt(var / n)

    by_fam = defaultdict(list)
    for task, d in task_deltas:
        by_fam[family(task)].append(d)
    M = len(by_fam)
    macro = sum(sum(v) / len(v) for v in by_fam.values()) / M
    if M > 1:
        fam_res = [sum(x - mean for x in v) for v in by_fam.values()]
        cse = math.sqrt((M / (M - 1)) * sum(r * r for r in fam_res)) / n
    else:
        cse = se

    wins = sum(1 for x in vals if x < -1e-9)
    losses = sum(1 for x in vals if x > 1e-9)
    rel = (100.0 * sum(vals) / sum(task_refs)) if task_refs else 0.0
    return dict(n=n, mean=mean, se=se, cse=cse, macro=macro, M=M,
                wins=wins, losses=losses, p=sign_p(wins, wins + losses), rel=rel)


def enc_stats(rows, enc):
    sub = [r for r in rows if r[0] == enc]
    return cluster_stats([(r[1], r[3]) for r in sub], [r[5] for r in sub])


def paired_task_stats(rows):
    """Pair BGE and MiniLM on the same task (average per task first -> n <= 100 tasks),
    so BGE and MiniLM are never treated as 200 independent observations."""
    by_task = defaultdict(list)
    ref_task = defaultdict(list)
    for enc, task, _split, delta, _dlr, r16 in rows:
        if enc in ("bge", "minilm"):
            by_task[task].append(delta)
            ref_task[task].append(r16)
    paired = [(t, sum(v) / len(v)) for t, v in sorted(by_task.items()) if len(v) == 2]
    refs = [sum(ref_task[t]) / len(ref_task[t]) for t, _ in paired]
    return cluster_stats(paired, refs)


def stats(rows):
    """Backward-compatible helper (used by proto/screen.py on single-encoder rows)."""
    if not rows:
        return None
    encs = {r[0] for r in rows}
    if len(encs) == 1:
        return cluster_stats([(r[1], r[3]) for r in rows], [r[5] for r in rows])
    return paired_task_stats(rows)


def detail(i):
    rows = load(i)
    for enc in ("bge", "minilm"):
        s = enc_stats(rows, enc)
        if s:
            print(f"{enc:7} n={s['n']:3}  Δ={s['mean']:+.4f} ± {s['cse']:.4f} (cluster SE; naive {s['se']:.4f})  "
                  f"macro={s['macro']:+.4f}  better {s['wins']}/{s['wins'] + s['losses']}  sign p={s['p']:.2g}")
    p = paired_task_stats(rows)
    if p:
        print(f"{'paired':7} n={p['n']:3}  Δ={p['mean']:+.4f} ± {p['cse']:.4f} (cluster SE)  "
              f"macro={p['macro']:+.4f}  better {p['wins']}/{p['wins'] + p['losses']}  sign p={p['p']:.2g}")
    fams = defaultdict(list)
    for r in rows:
        fams[family(r[1])].append(r[3])
    print()
    for f, v in sorted(fams.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
        m = sum(v) / len(v)
        print(f"  {f:28} {len(v):3}  {m:+.4f}  better {sum(x < -1e-9 for x in v)}/{len(v)}")


def _flags(idea_id):
    tags = []
    if idea_id in ZERO_FIT_CACHE:
        tags.append("cache")
    if idea_id in NESTS_REF:
        tags.append("nests ref")
    return f" *[{', '.join(tags)}]*" if tags else ""


def _fmt_enc(s):
    if not s:
        return "—"
    tag = "" if s["n"] >= 100 else f" ({s['n']})"
    return f"{s['mean']:+.4f} ± {s['cse']:.4f} ({s['macro']:+.4f}) [{s['wins']}/{s['wins'] + s['losses']}]{tag}"


def table():
    pri = list(csv.DictReader(open(DOC / "idea_priors.tsv"), delimiter="\t"))
    titles = dict(EXTRA_TITLES)
    for line in open(DOC / "improvements.md"):
        if line[:1].isdigit() and ". " in line and "**" in line:
            n, rest = line.split(". ", 1)
            titles[n] = rest.split("**")[1].rstrip(".")

    exp = [p for p in pri if p["kind"] in ("E", "X") and p["d_pred"]]
    exp.sort(key=lambda p: (float(p["d_pred"]), -float(p["p_win"])))
    prior_rank = {p["id"]: k + 1 for k, p in enumerate(exp)}
    pri_by_id = {p["id"]: p for p in pri}

    # Collect all candidate IDs: all pre-registered E/X ideas + registered extras with dumps.
    seen_ids = [p["id"] for p in exp]
    for eid in sorted(EXTRA_TITLES, key=int):
        if eid not in pri_by_id and (RES / eid).exists() and any((RES / eid).glob("*.json")):
            seen_ids.append(eid)

    tracks = {"A": [], "B": [], "C": [], "D": []}
    screened = []
    bge_only = []

    for iid in seen_ids:
        run_id = iid
        # Only substitute VARIANT when it has both encoders complete; otherwise keep original
        # if original has both encoders, or show the BGE-only variant separately.
        if iid in VARIANT and (RES / VARIANT[iid]).exists():
            v_rows = load(VARIANT[iid])
            v_bge, v_mlm = enc_stats(v_rows, "bge"), enc_stats(v_rows, "minilm")
            if v_bge and v_bge["n"] >= 95 and v_mlm and v_mlm["n"] >= 95:
                run_id = VARIANT[iid]
        rows = load(run_id)
        sb = enc_stats(rows, "bge")
        sm = enc_stats(rows, "minilm")
        scr_file = RES / iid / "screen.txt"
        is_screened = scr_file.exists() and scr_file.read_text().strip().startswith("1")

        # Complete two-encoder entry (both BGE and MiniLM >= 95 tasks).
        if sb and sb["n"] >= 95 and sm and sm["n"] >= 95:
            sp = paired_task_stats(rows)
            tracks[track_of(iid)].append((iid, run_id, sp, sb, sm))
        elif is_screened and sm and sm["n"] >= 95:
            screened.append((iid, run_id, sm, sb))
        elif sb and sb["n"] >= 95 and not sm:
            bge_only.append((iid, run_id, sb))

    L = [
        "# Improvement ideas: predicted against measured",
        "",
        "Generated by `proto/ideas_summary.py` from `research/idea_priors.tsv` (predictions, "
        "committed before any experiment in fc2d02e) and `proto/results/ideas/`.",
        "",
        "## Reporting conventions",
        "",
        "- **Reference:** LR + 16 levels, shared c, C down to 0.03 (`idea 0`). Single-setting refits "
        "(`132`, `133`) are compared against `idea 9999` (the same single-setting refit without the change).",
        "- **Statistical aggregation (no $N=200$ pooling inflation):** BGE and MiniLM run on the same "
        "100 tasks (split 0) and are never treated as 200 independent observations. Each encoder is "
        "reported separately as `mean ± cluster-SE (macro-family mean) [wins/non-ties]`, where "
        "`cluster-SE` clusters across the 12 task families (preventing 23 CUAD + 15 Wikipedia chemistry "
        "tasks from deflating SEs) and `macro` gives each family equal weight. The **Paired Δ** column "
        "averages BGE and MiniLM per task first ($n \\le 100$ tasks) before computing family-clustered SE "
        "and the two-sided task-level sign test $p$.",
        "- **Operating tracks:** Results are split into four tracks so inductive single-encoder estimators "
        "(**Track A**) are not mixed with transductive batch-test methods (**Track B**), multi-encoder / "
        "extra-perception banks (**Track C**), or external baselines (**Track D**). Ideas screened out on "
        "MiniLM are listed in a separate section rather than mixed into two-encoder rankings.",
        "- **Tags:** `*[cache]*` = zero extra model fits (computed from `idea 0`'s cached probabilities); "
        "`*[nests ref]*` = validation pool explicitly includes the unmodified reference candidates.",
        "",
    ]

    track_meta = [
        ("A", "Track A — Inductive, same encoder (core statistical improvements)"),
        ("B", "Track B — Transductive (uses unlabeled test inputs `t.xt`)"),
        ("C", "Track C — Multi-encoder & extra perception / text-level banks"),
        ("D", "Track D — External baselines & fairness controls"),
    ]

    for key, heading in track_meta:
        items = tracks[key]
        items.sort(key=lambda x: x[2]["mean"])
        L += [f"## {heading}", ""]
        if not items:
            L += ["*No two-encoder completed runs yet in this track.*", ""]
            continue
        L += [
            "| Rank | Prior | Idea | Paired Δ (n≤100) | ± cluster SE | Macro Δ | Sign p | BGE Δ ± cSE (macro) [W/N] | MiniLM Δ ± cSE (macro) [W/N] |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for rank, (iid, _rid, sp, sb, sm) in enumerate(items, 1):
            pr = str(prior_rank[iid]) if iid in prior_rank else "—"
            title = titles.get(iid, iid)
            L.append(
                f"| {rank} | {pr} | {iid}. {title}{_flags(iid)} | "
                f"{sp['mean']:+.4f} | {sp['cse']:.4f} | {sp['macro']:+.4f} | {sp['p']:.2g} | "
                f"{_fmt_enc(sb)} | {_fmt_enc(sm)} |"
            )
        L.append("")

    if bge_only:
        bge_only.sort(key=lambda x: x[2]["mean"])
        L += [
            "## BGE-only completed runs (variants & controls without MiniLM yet)",
            "",
            "| Track | Idea | BGE Δ ± cluster SE (macro) [W/N] | Sign p |",
            "| --- | --- | --- | ---: |",
        ]
        for iid, _rid, sb in bge_only:
            title = titles.get(iid, iid)
            L.append(f"| {track_of(iid)} | {iid}. {title}{_flags(iid)} | {_fmt_enc(sb)} | {sb['p']:.2g} |")
        L.append("")

    if screened:
        screened.sort(key=lambda x: x[2]["mean"])
        L += [
            "## Screened out on MiniLM (BGE skipped by `proto/screen.py`)",
            "",
            "| Track | Prior | Idea | MiniLM Δ ± cluster SE (macro) [W/N] | MiniLM sign p | BGE (pre-screen) |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
        for iid, _rid, sm, sb in screened:
            pr = str(prior_rank[iid]) if iid in prior_rank else "—"
            title = titles.get(iid, iid)
            L.append(
                f"| {track_of(iid)} | {pr} | {iid}. {title}{_flags(iid)} | "
                f"{_fmt_enc(sm)} | {sm['p']:.2g} | {_fmt_enc(sb)} |"
            )
        L.append("")

    L += [
        "## Predictions for the experiment ideas, in prior rank order",
        "",
        "| Prior rank | Idea | Kind | P(win) | Predicted Δ | Why |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for p in exp:
        L.append(
            f"| {prior_rank[p['id']]} | {p['id']}. {titles.get(p['id'], p['id'])} | {p['kind']} | "
            f"{float(p['p_win']):.2f} | {float(p['d_pred']):+.4f} | {p['why']} |"
        )
    (DOC / "idea_trials.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        detail(sys.argv[1])
    else:
        table()
