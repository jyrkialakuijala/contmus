# Handover (2026-12-30)

State of the search for better text classification on frozen embeddings. The metric is bits per test
row (mean −log₂ p of the right class), lower is better. The full chronological record, with every
plan written before seeing any score, is in `research/idea_notes.md` (and `research/mpnet_extension.md`
for the MPNet extension). Nothing is running in the background.

## Recommended models
1. **Lightweight default (small/base encoders only): `619 + e5`** (`619c` + `j_e5`, 6 families, uniform prior).
   Confirmed across development splits 0–1, 24 non-legal held-out tasks, and 30 legal held-out tasks.
   - *Experimental 3-small-encoder variant:* `619 + e5 + mpnet` (7 families; −0.0072 dev 0, −0.0058 dev 1,
     −0.0055 non-legal, 4/4 on `small_legal`; see `research/mpnet_extension.md`).
2. **New state of the art (560M encoders affordable): `619 + e5 + j_me5l_m3_tap`** (7 families, uniform prior).
   Adds ONE jointly fused family combining `[BGE; me5l; bgem3_2048; 0.5·me5l_L16; TF-IDF]` + reading banks
   `BGE, me5l, bgem3_2048, char`, where `me5l_L16` is the **zero-extra-forward-pass layer-16 (2/3-depth) mean
   hidden state** of 24-layer `intfloat/multilingual-e5-large` (center-then-unit normalized strictly inside
   each CV fold). **Confirmed across every English pool, and the 2/3-depth Layer-16 law was independently
   confirmed on 43 virgin multilingual tasks across 8 languages.**

| Pool (BGE) | 7210 (LR) | 617 | 619 | 619 + e5 | `+e5+mpnet` | `+me5l+bgem3` (8 fam) | **`619 + e5 + j_me5l_m3_tap` (7 fam)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev split 0 (100 tasks) | 0.492 | 0.453 | 0.4308 | 0.4112 | 0.4043 | 0.4014 | **0.3965** (with `mpnet`+`both`: **0.3931**) |
| Dev split 1 (100 tasks) | — | — | 0.4307 | 0.4087 | 0.4032 | 0.4000 | **0.3953** (with `mpnet`+`both`: **0.3932**) |
| Held-out non-legal (`nl_bge:0`, 24) | 0.6799 | 0.6378 | 0.6225 | 0.6031 | 0.5976 | 0.5870 | **0.5750** (−0.0281 vs `619+e5`, 22/24 vs `+both`, p = 3.6·10⁻⁵) |
| Held-out legal (`new:0`, 30) | — | 0.3751 | 0.3444 | 0.3298 | — | 0.3215 | **0.3176** (−0.0122 vs `619+e5`, 21/29 noDiv vs `+both`, p = 0.024) |

**Update 2026-12-28:** the table was fitted with one constant backoff prior, which lets the fit recover training labels.
With the leave-one-out prior (now the code's behaviour) the champion scores **0.5700** on held-out non-legal
(−0.0050 ± 0.0025, 17/24, p = 0.064; all of it on tasks with more than two classes) and **0.3170** on held-out legal
(−0.0005 ± 0.0008, no change). On the development splits (refitted 2026-12-29) 619 / 619 + e5 / champion score
0.4299 / 0.4104 / **0.3956** (split 0) and 0.4310 / 0.4082 / **0.3947** (split 1): the prior changes the champion by −0.0010 and
−0.0006 only, and the gain on tasks with more than two classes does not repeat there. Details: `research/idea_notes.md`, "Leave-one-out prior in the champion".

**Fresh English pool (2026-12-28): the champion is confirmed.** On 29 public tasks never scored before (`fresh:0`, plan and
pass mark fixed beforehand, leave-one-out prior) mean bits are LR 0.8141, 619 0.7267, 619 + e5 0.7109, champion **0.6639**;
champion − (619 + e5) is **−0.0470 ± 0.0093** (27/29, p = 1.6·10⁻⁶; −0.0415 over 22 sources), accuracy 82.31 → 83.55 %.
Details: `research/idea_notes.md`, "Fresh English pool". The pool is now used up as an unseen test.

**Outside English (2026-12-30): the unchanged champion works.** On 37 tasks in 7 other languages it scores **0.8985** bits, against
0.9310 for 619 on BGE-M3: −0.0324 ± 0.0077 (32/37, p = 7.4·10⁻⁶; plan and pass mark fixed beforehand). No gain in Swahili.
BGE-M3 as own encoder is no better (0.8967). Do not use 619 + e5 there (1.6318). Details: `research/idea_notes.md`, "Champion
outside English".

**Simplification to consider:** `j_me5l_m3_tap` alone is within 0.0025 bits of the 7-family champion on all six pools (−0.0025 to
+0.0016). Seen afterwards, not planned.

## Universal finding: the 2/3-depth Layer-16 law (zero extra forward pass)
On deep (24-layer) retrieval-trained encoders (`intfloat/multilingual-e5-large`, `BAAI/bge-m3`), the final 8 layers
specialize aggressively for cross-lingual/retrieval alignment and discard pre-contrastive syntax, style, sentiment,
and language-specific nuance. Tapping layer 16 (mean-pooled, center-then-unit normalized on training rows only,
weight `β = 0.5`) alongside the final layer costs **zero extra forward passes** and gains consistently everywhere:
- **English families (`j_me5l_tap` vs `j_me5l`, same 7 families):**
  - Dev split 1: −0.0022 ± 0.0012 without Diversity (62/95, p = 0.0017).
  - Non-legal held-out (24): **−0.0074 ± 0.0020** (18/24, p = 0.011).
  - Legal held-out (30): **−0.0031 ± 0.0011** without Diversity 2 (22/29, p = 0.0081).
- **Virgin 43-task, 8-language multilingual test (`ml_generalization_test.py`, zero tuning, fixed `β = 0.5` from English):**
  - `me5l + 0.5·me5l_L16 − me5l`: **−0.0245 ± 0.0046** on 37 non-English tasks (31/37, p = 4.1·10⁻⁵).
  - `bgem3 + 0.5·bgem3_L16 − bgem3`: **−0.0361 ± 0.0058** on 37 non-English tasks (**36/37**, p = 5.5·10⁻¹⁰).
  - Added to `[bgem3; me5l; TF-IDF]`: **−0.0265 ± 0.0041** non-English (**36/37**, p = 5.5·10⁻¹⁰; with both L16 taps + `bgem3_sparse`: **−0.0319 ± 0.0045**, 36/37).
  - **Every single one of the 8 languages wins** (`bgem3_L16`: Russian −0.0555, Arabic −0.0522, Swahili −0.0517, German −0.0425, Japanese −0.0348, Finnish −0.0285, Chinese −0.0206; `me5l_L16`: Swahili −0.0488, Japanese −0.0385, German −0.0317, Arabic −0.0294).
- Does **not** help shallower 12-layer base/small encoders (`BGE-base` L8, `e5-small` L8) next to `[BGE; e5; TF-IDF]`.

## What was learned
| Idea | Verdict |
|---|---|
| `multilingual-e5-large` (`j_me5l`) & `BAAI/bge-m3` 2048-tok (`j_bgem3`) | **Confirmed everywhere:** `me5l` dominates non-legal (−0.0167), 2048-tok `bge-m3` dominates long legal (−0.0085; 2048 vs 512 tokens −0.0015, p = 0.0018); joint fusion beats separate BMA families |
| 2/3-depth Layer-16 tap (`me5l_L16`, `bgem3_L16`, zero extra pass) | **Confirmed across English + 8 virgin languages:** −0.003 to −0.007 in English `619+e5+j_me5l_tap`; −0.025 to −0.036 across 37 virgin non-English tasks (36/37) |
| `e5-small` as second encoder (`j_e5`) | **Confirmed everywhere:** −0.0194 non-legal (22/24), −0.0146 legal held-out (24/30; −0.0065 without Diversity 2, 23/29) |
| `mpnet` as third small encoder (`j_mpnet`) | Strong on dev 0 (−0.0072 noDiv), dev 1 (−0.0058), non-legal (−0.0055), and 4/4 `small_legal`; needs larger fresh pool (`research/mpnet_extension.md`) |
| BGE-M3 contextual sparse head (`sparse_linear.pt`, `splex`) | **Huge standalone lexical win** (−0.022 to −0.058 vs `lexlr` in English; −0.672 Chinese, −0.589 Japanese vs TF-IDF), **not confirmed** on top of dense `619+e5+me5l+bgem3` (`bge:1` +0.0005, `nl_bge:0` 0.0000) |
| BGE-M3 sparse-pruned ColBERT MaxSim (410) | Strong on `bgem3` alone (−0.0088, 61/94), absorbed by `base_ultra` (+0.0009) |
| Sentence second moments (`sent_m2`, 702 follow-up) | −0.0054 next to `[BGE; e5; TF-IDF]` LR (46/67, p = 3.3·10⁻⁶); inside `619 + e5` (`j_m2`) real but small (−0.0010, 56/95, below 0.002 bar; kernel readings + `tot` absorb ~80%) |
| Soft OR over sentences (701, `sw`) | −0.013 noDiv in plain LR; not confirmed on top of `619 + e5` (dev 1 −0.0051 p = 0.66; non-legal 0.000; legal held-out −0.0092, 10/22, p = 1) |
| Tempered / log-linear (PoE) BMA (`meta_pool.py`) | Improves win count (62/95), mean gain too small (−0.0007 to −0.0011, below 0.002 bar) |
| Nyström NLI cross-encoder prototypes (`nli-deberta-v3-small`) | Rejected (+0.0017 noDiv, lost to both `deberta_cls` and `bge_proto`; strong only on tweet sentiment −0.065) |
| Matched case–control LR & local boundary metric (718) | Rejected: blend −0.0020 (tied unmatched −0.0016); local metric bank −0.0014 noDiv (tied unmatched global-discriminant control −0.0012) |
| De Bruijn text (707), order commutator/`shuf` (708), negation parity (709) | Anonymization (−0.0046) and `shuf` (−0.0071) helped plain BGE LR, both absorbed by `[BGE; e5; TF-IDF]` (+0.0004); negation parity rejected (+0.0018) |
| Leaky reader (705), Lévy area (706), heat flow (711), GPT-2 surprise (712) & fill-in-the-blank (715), code length (713), learned prior (716), encoder innovation (719), 1/n extrapolation (720b) | All rejected next to `[BGE; e5; TF-IDF]` / `619 + e5` (code-length order-5 byte LM works standalone: 0.661 vs 1.087 order-0; heat flow works on words alone: −0.025) |

### Core principles established
- **Three real levers:** (1) distinct/stronger encoders (`e5`, `mpnet`, `me5l`, `bgem3_2048`), (2) longer context (>512 tokens via `bgem3_2048`, especially on legal tasks), and (3) **2/3-depth intermediate-layer tapping** on deep (24-layer) retrieval encoders (`me5l_L16`, `bgem3_L16`) at zero extra forward-pass cost.
- **Screen directly next to the real baseline:** single-encoder tweaks and text perturbations (`shuf`, `anon`, `word_heat`, `sw`, `sent_m2`, `colbert`) routinely gain 0.005–0.015 bits on plain BGE LR and vanish once `[BGE; e5; TF-IDF]` and nonlinear kernel readings (`dense`, `char`, `ricci`, `tot`) are in the model.
- **Diversity** (5 dev tasks, 1 legal held-out task) gains 0.1–0.5 bits from sentence-level or multi-encoder models and dominates means; always report every mean with and without it. Its texts state their own answer: the label is 1 exactly when neither verdict sentence contains "not" (1836 of 1836 rows, `proto/candidate_checks.py`), so it is not a test of rules.

## Quick reproduction commands (from `proto/`)
```sh
# Score the confirmed big-encoder and zero-cost L16-tap champion families
../.venv/bin/python big_enc_family.py report bge:0 bge:1 nl_bge:0 new:0
../.venv/bin/python fusion_tap_family.py report bge:0 bge:1 nl_bge:0 new:0
../.venv/bin/python bgem3_sparse_family.py report bge:0 bge:1 nl_bge:0 new:0

# Re-print the virgin 43-task, 8-language multilingual test
../.venv/bin/python ml_generalization_test.py --report
```

## Next steps
1. **A classifier for new texts:** `champion.py` scores only benchmark tasks from cached embeddings. Package `j_me5l_m3_tap` (alone, see above) with `fit(texts, labels)` and `predict_proba(texts)`, and check it against the recorded predictions.
   Untested in the full model: the `bgem3_L16` tap, which helped linear models outside English.
2. **MPNet on the fresh English pool:** the champion is confirmed there (`fresh:0`); `619 + e5 + mpnet` has not been fitted on it. `proto/prep_fresh.py` rebuilds the pool.
3. **Generalize 2/3-depth tapping to other 24-layer encoders** (e.g. `bge-large-en-v1.5`, `e5-large-v2`, `gte-large` if fetched).

## Where things are (`proto/`)
| File | Purpose |
|---|---|
| `family_dump.py`, `portfolios.py`, `added_family.py`, `precond_fit.py` | Core family fits, scoring, and converging solver (`added_family.py` supports `enc:split`) |
| `champion.py`, `test_champion.py` | The recommended 7-family model in one program (one task per process), A/B of its backoff prior |
| `big_enc_bench.py`, `big_enc_family.py` | Screening & full families for `me5l`, `bgem3_2048`, `bgem3_512`, `labse` |
| `internal_tap_bench.py`, `midlayer_screen.py`, `fusion_tap_family.py` | Zero-extra-pass middle-layer taps (`me5l_L16`, `bge_L8`, `e5_L8`) and joint fusion (`j_me5l_m3_tap`) |
| `bgem3_sparse_bench.py`, `bgem3_sparse_family.py`, `bgem3_m3all_bench.py` | BGE-M3 sparse lexical (`sparse_linear.pt`, `splex`), L12/L16/max, and ColBERT MaxSim (410) |
| `ml_generalization_test.py` | Virgin 43-task, 8-language multilingual generalization test |
| `meta_pool.py`, `nli_proto_bench.py`, `matched_cc_bench.py` | Tempered/PoE BMA, Nyström NLI cross-encoder, and Idea 718 matched case–control |
| `text_perturb_bench.py`, `sentence_order_bench.py`, `joint_screen_bench.py`, `gpt2_cov_bench.py`, `innov_bench.py`, `codelen_bench.py`, `codelen_core.cpp`, `m2_family.py` | Earlier §22 screening benches and `j_m2` (committed in `92dd3f55` / `0f18972b`) |
| `mpnet_extension.py`, `prep_small_legal.py`, `test_core_regressions.py`, `test_mpnet_extension.py` | Parallel MPNet extension and regression test suite |

## Git / workspace state
Everything up to 2026-12-23 is committed on `main` (Experiments A–I in `74efbda20`, MPNet in `694baebf6`, the core
fixes in `6b1cc6646` and `278395c88`).

## Pitfalls
- **Only on this machine:** `proto/cache/` (texts, embeddings, `bgem3_sparse`, `me5l_L16`, `bge_sents`) and the `.npz` dumps in `proto/results/families*/` are not in git.
- **Memory:** use at most 8 CPU workers; on GPU, raise `set_per_process_memory_fraction` when loading 560M encoders or long-sentence tasks (12–14 GB works cleanly on the 32 GB RTX 5090).
- **Center-then-unit for intermediate layers & causal LMs:** raw middle-layer hidden states (`me5l_L16`, `bgem3_L16`) and GPT-2 hidden states have large constant offsets (`|h| ≈ 380`); always center using training rows *before* row-normalizing to unit length (strictly inside each CV fold).
- **Offline GPT-2 cache:** `openai-community/gpt2-medium` lacks tokenizer vocab files locally; load tokenizer from `openai-community/gpt2`.
- **Multilingual `tasks.txt` duplicate:** `cache/mteb/ml_me5l/tasks.txt` lists `MLMultilingualSentiment_zh` twice; deduplicate with `sorted(set(...))` (43 unique tasks).
- **One instance per pool:** the dump scripts are resumable via atomic rename, with no file locks.
- **arXiv** (1.3·10⁶ sentences) is left out of the sentence-level tests.
- Standard errors are clustered by task family (or base task name on multilingual). Split 1 re-divides the rows of the same tasks; it is not new data.
- **What to try next:** `experiment-candidates-55.md` lists 181 candidate experiments and the results of quick checks on stored data. Two matter here: the stored answers of the local language model improve the fused family by 0.0131 ± 0.0028 bits on development tasks, and 23 of the 30 legal held-out tasks share 60 to 100 % of their texts with development tasks.
- **Language model beside the champion:** passed its planned test on 25 fresh tasks: champion × answers^0.10 gains 0.0261 ± 0.0107 bits (18/25, p = 0.043), at one question to the local model per text (`proto/fresh_llm.py`, end of `research/idea_notes.md`). Asking only when the champion's top probability is below 0.90 keeps the gain (−0.0320 ± 0.0080 on 17096 further rows, 23/25, against −0.0326 for always asking) with 45 % of the questions. Still open: texts newer than the model, and more than 26 classes.
- **Method or encoders:** plain logistic regression on the champion's own inputs reaches 0.6944 bits on the fresh tasks, against 0.8141 on BGE alone and 0.6639 for the champion. So 80 % of the lead is the inputs. The neighbour readings gain 0.0202 ± 0.0055 over 83 tasks: 0.09 with more than 20 classes, 0.004 with two (`proto/linear_twin.py`, end of `research/idea_notes.md`).
- **Equal votes for every class (dropped, 2027-01-01):** large gains on MTOPIntent (−0.162 and −0.077 bits) and IFlyTek (−0.025) did not hold on 11 other many-class sources (+0.0041 ± 0.0041, 5/11). It acts only where classes have one training row, and ten of the eleven sources have none, so the question is still open for tasks with many rare classes (`proto/equal_votes.py`, end of `research/idea_notes.md`).
