# Handover (2026-12-21)

State of the search for better text classification on frozen embeddings. The metric is bits per test
row (mean −log₂ p of the right class), lower is better. The full record, with plans written before
the results, is in `research/idea_notes.md`; this page is the short version.

## Recommended model
**619 + e5** (`619c` + `j_e5`): a Bayesian model average of six families with a uniform prior, weighted by the
evidence of 5-fold cross-validation, refitted on all rows. **Confirmed across all three pools** (dev splits 0–1,
24 held-out non-legal tasks, and 30 held-out legal tasks).

| Pool (BGE) | 7210 (LR) | 617 | 619 | **619 + e5** | Δ vs 619 |
|---|---|---|---|---|---|
| Held-out non-legal (24 tasks) | 0.680 | 0.638 | 0.623 | **0.603** | −0.0194 ± 0.0038 (22/24, p = 3.6·10⁻⁵) |
| Held-out legal (`new:0`, 30 tasks) | — | 0.375 | 0.344 | **0.330** | −0.0146 ± 0.0089 (24/30, p = 0.0014); without Diversity 2 −0.0065 ± 0.0024 (23/29, p = 0.0023) |

619 also passed on 30 held-out legal tasks and 24 non-legal tasks with MiniLM in place of BGE.

## What was learned
| Idea | Verdict |
|---|---|
| e5 as a second encoder (`j_e5`) | **Confirmed everywhere:** −0.0194 on non-legal (22/24), −0.0146 on legal held-out (24/30; −0.0065 without Diversity 2, 23/29); mpnet + e5 + gte −0.026 on non-legal |
| Soft OR over sentences (701, `sw`) | −0.013 without Diversity in plain LR; not confirmed on top of 619 + e5 (split 1 −0.0051, p = 0.66; non-legal 0.000; legal held-out −0.0092, 10/22, p = 1) |
| Learned question / attention over sentences (703) | −0.010 without Diversity in plain LR only (non-convex, beaten by soft OR) |
| Sentence second moments (`sent_m2`, 702 follow-up) | **−0.0054 ± 0.0028** without Diversity next to `[BGE; e5; TF-IDF]` LR (46/67, p = 3.3·10⁻⁶; fixed β = ½ 53/67, p = 1.8·10⁻⁶). In `619 + e5` (`j_m2`), real but small: **−0.0010 ± 0.0005** (56/95, p = 0.019; standalone 66/100, p = 0.0012), below the 0.002-bit bar because kernel readings + `tot` absorb ~80 % of it |
| Pairs of facts (702, cross-sentence `i ≠ j`) | −0.0033 next to `[x; mean_s]` LR, beaten by within-sentence second moments `sent_m2` (−0.0071); learned rank-8 pairs 0.000 |
| Leaky reader (705) & Lévy area (706) | Rejected (+0.0009 and +0.0002 without Diversity) |
| De Bruijn text (707) & entity anonymization | Fresh-index anonymization beats De Bruijn coreference (−0.0046 vs BGE LR, 64/94); absorbed by `[BGE; e5; TF-IDF]` (+0.0004) |
| Order commutator & word-shuffled BGE (708) | `shuf` gains −0.0071 vs BGE LR (59/94; −0.0073 on short texts) and `ord` beats dropout control; absorbed by `[BGE; e5; TF-IDF]` (+0.0004) |
| Negation parity (709) | Rejected (+0.0018 without Diversity, tied filler control) |
| Heat flow on vocabulary (711) | −0.025 for words alone, nothing next to BGE (+0.0005) |
| GPT-2-medium: surprise words (712) & fill-in-the-blank (715) | Rejected next to `[BGE; e5; TF-IDF]` (+0.0064 and +0.0030; `gpt2_mean` +0.0017) |
| Classify by code length (713, order-5 byte LM) | Strong standalone (0.6607 vs 1.0869 order-0 control, 97/100; no encoder needed), adds nothing to `619 + e5` (+0.0003) |
| Prior covariance from other tasks (716) | Harmful: useful directions are specific to a task |
| Encoder innovation (719, e5 residual orthogonal to BGE) | Rejected (+0.0005 as 4th bank, +0.0024 replacing e5 bank, without Diversity) |
| Extrapolation to infinite data (720b) | Nothing |
| Multi-resolution BGE windows; paragraphs; first/last weights | Not confirmed; equal sentence weights are best |

### Core takeaway
- **New encoder diversity is the only remaining large lever** (`619 + e5` gains −0.015 to −0.020 across all pools; `mpnet + e5 + gte` reaches −0.026 on non-legal, and `j_all` reaches −0.031 to −0.034 on dev).
- Ideas that beat plain BGE LR by 0.005–0.015 bits (`shuf`, `anon`, `word_heat`, `sw`, `sent_m2`) are mostly or wholly absorbed once `[BGE; e5; TF-IDF]` and nonlinear kernel readings (`dense`, `char`, `ricci`, `tot`) are present. Always screen new ideas directly next to `[BGE; e5; TF-IDF]` (and then inside `619 + e5`).
- **Diversity** (5 development tasks, 1 legal held-out task) gains 0.1–0.5 bits from sentence-level or multi-encoder models and dominates means. Report every mean with and without it.

## Next steps
1. **Build a fresh held-out pool** before testing any new model (the 30 legal and 24 non-legal held-out pools have now been used for `619` and `619 + e5`; `prep_nonlegal.py` shows the overlap-checked template).
2. **Test stronger / genuinely distinct encoders** (cached locally: `BAAI/bge-m3` 568M/1024d/8192-tok, `all-mpnet-base-v2`, `gte-small`) as a 3-encoder family or 7th family alongside `619 + e5`, evaluated on the fresh held-out pool.
3. Remaining minor untested ideas in `research/improvements.md` §22: 704 (knockouts), 710 (sentence bootstrap temperature), 714 (background English Dirichlet prior), 717 (question as prior mean), 718 (matched case–control). Based on the pattern above, expect small effects unless they bring genuinely new external information.

## Where things are (`proto/`)
| File | Purpose |
|---|---|
| `family_dump.py` | Fits the model families once per task: `--set joint, enc2, win, units, asks`, `--converged`, `--only` |
| `portfolios.py`, `added_family.py`, `nonlegal_test.py`, `or_test.py` | Score mixes from the dumps, paired tests (`added_family.py` now supports `enc:split`, e.g. `new:0`) |
| `precond_fit.py` | Converging solver for the families with readings |
| `prep_nonlegal.py`, `prep_newpool.py`, `embed_more.py` | Held-out pools and embeddings (`embed_more.py` now supports `--ref new`) |
| `embed_units.py`, `embed_asks.py`, `embed_windows.py`, `text_units.py` | Sentences, question weighting, windows |
| `sentence_weights.py`, `sentence_pool.py`, `sentence_family.py` | First/last weights, soft OR and learned question |
| `prior_bench.py`, `word_heat.py` | Ideas 716, 720b, 711 |
| `text_perturb_bench.py`, `joint_screen_bench.py`, `gpt2_cov_bench.py` | Ideas 707, 708, 709, 712, 715, `sent_m2` |
| `sentence_order_bench.py`, `m2_family.py` | Ideas 702, 705, 706, and `j_dq`/`j_m2` families |
| `innov_bench.py`, `codelen_bench.py`, `codelen_core.cpp` | Ideas 719 (encoder innovation) and 713 (order-5 byte LM) |

Pools: `bge:0`, `bge:1` (two splits of the 100 development tasks), `minilm:0`, `new:0` (legal held-out), `nl_bge:0`,
`nl_minilm:0` (non-legal held-out).

## Pitfalls
- **Only on this machine:** `proto/cache/` (texts, embeddings) and the `.npz` dumps in `proto/results/families*/` are not in git.
- **Memory:** use at most 8 CPU workers; on GPU, `Encoder` defaults to a 2 GB cap (`set_per_process_memory_fraction`), which needs raising (e.g., 8–12 GB) for long-sentence tasks like Patent.
- **Offline GPT-2 cache:** `openai-community/gpt2-medium` lacks tokenizer vocab files locally; load tokenizer from `openai-community/gpt2` (same 50,257 BPE vocab) and always center GPT-2 hidden states *before* unit-normalizing (constant spike `|h| ≈ 380`).
- **One instance per pool:** the dump scripts are resumable but have no locks.
- **arXiv** (1.3·10⁶ sentences) is left out of the sentence-level tests.
- Standard errors are clustered by task family. Split 1 re-divides the rows of the same tasks; it is not new data.
