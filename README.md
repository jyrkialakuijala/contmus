# contmus: Contrastive Multi-Scale Softmax

*What if you ran Photoshop's unsharp mask on a filing cabinet of past examples—and then put that cabinet in the same room as logistic regression?*

**contmus** started with an obsession: build small, explicit, data-efficient predictors scored strictly in **bits**, keeping giant neural networks locked outside the decision core (used only as frozen encoders or untrusted hypothesis proposers). Along the way, following the data turned that idea into **Scale-Space Logistic Regression (SSLR)**—a tiny, fast classifier that pairs a flat linear rule with multi-temperature "precedent lookup" over stored examples.

---

## The 30-second pitch

Every predictor has a blind spot:

- **Logistic regression** draws one flat fence per class. It is great at subtle global rules and multi-label combinations, but struggles with rare classes (<10 examples) and topics split into separate islands.
- **Nearest-neighbor / key–value softmax** reasons by precedent—looking up similar past examples and counting their labels. Reading the *same* memory at multiple softmax temperatures acts like a zoom dial: **cold** reads the ~5 closest precedents, **warm** reads the neighborhood default, and **subtracting the blur** (contrastive softmax) makes local exceptions pop out.

**Scale-Space Logistic Regression** simply adds the two in log-probability space:

$$z_k(x) = \underbrace{b_k + w_k^\top x}_{\text{global rule}} \;+\; \underbrace{\sum_{j=1}^{16} c_j \log p(y = k \mid x; \tau_j)}_{\text{multi-scale precedent memory}}$$

No encoder fine-tuning. About **0.05 ms per query** on CPU (<1% of encoding cost). Scored honestly in **bits per label** (where overconfident mistakes hurt).

---

## Which classifier should I use?

**Start with 619 + e5 for text classification when both frozen encoders are available.** It averages six model families using five-fold cross-validation evidence. The E5 family concatenates BGE, E5 and TF-IDF features and computes separate neighborhood scores for each encoder and for character features.

| Evaluation pool | 619 | 619 + e5 | 619 + e5 + MPNet |
|---|---:|---:|---:|
| 24 non-legal tasks | 0.6225 | 0.6031 | 0.5976 |
| 30 legal tasks | 0.3444 | 0.3298 | 0.3293 |

These scores were fitted before the leave-one-out prior fix. Refitted on 2026-12-28, 619 + e5 scores 0.5994 on the 24 non-legal held-out tasks (0.6031 before) and 0.3298 on the 30 legal ones (0.3297 before); see [research/idea_notes.md](research/idea_notes.md).

**If you can afford two 560M-parameter encoders** (multilingual-e5-large and BGE-M3), add the fused family `j_me5l_m3_tap`. On 29 fresh public English tasks, with the test and pass mark fixed before any score, it beat 619 + e5 on 27 of them:

| 29 fresh tasks | Logistic regression | 619 | 619 + e5 | 619 + e5 + `j_me5l_m3_tap` |
|---|---:|---:|---:|---:|
| Mean bits per test row | 0.8141 | 0.7267 | 0.7109 | **0.6639** |
| Mean accuracy | 79.57% | 81.94% | 82.31% | **83.55%** |

The same model, unchanged, also works in other languages: on 37 tasks in 7 languages it scores 0.8985 bits, against 0.9310 for 619 on BGE-M3 alone. It showed no gain in Swahili. Avoid 619 + e5 outside English (1.6318 bits), because its encoders only know English.

Values are mean bits per test row, with equal weight per task. Lower is better. MPNet helps on the non-legal pool. On legal tasks its small reduction in loss comes with a drop in mean accuracy from 91.36% to 91.14%. See the [model comparison](research/mpnet_extension.md) and [research handover](Handover.md).

The separate `rot-e5-bge` experiment asks whether one encoder can retrieve the same text embedded by the other. Its [retrieval results and implications for classification](research/mteb_report.md#encoder-alignment-and-classification) explain why the current classifier still uses both embeddings directly.

## Highlights (and plot twists) from the experiments

- **Beats logistic regression across 100 MTEB tasks:** SSLR wins on **143 / 198** non-tied runs (100 tasks × frozen BGE and MiniLM; 2 exact ties on single-class *SDSEyeProtection*) by **−0.0241 bits/label**, with the biggest payoffs on topics and rare classes (**−0.189 bits** on classes with fewer than 10 examples).
- **Zero-cost Bayesian Model Averaging fixes every losing family:** Instead of picking one lucky hyperparameter setting on a small validation set, averaging all already-fitted SSLR + LR grid models (`idea 720`) pushes the gain to **−0.0350 bits/label** (**149 / 198**, $p = 6.3 \times 10^{-13}$) with **zero losing task families**—and still beats full-grid LR-BMA (`idea 721`) by **−0.0228 bits/label** (**151 / 198**, $p = 6.4 \times 10^{-14}$)—at zero extra training cost.
- **The accidental universal constant (`0.17`):** Across **19 frozen text encoders** spanning an 11× range in spacing, the optimal temperature always lands at $\tau_{\text{peak}} \approx 0.17 \times d_1$ (the median nearest-neighbor distance). That turns out not to be magic, but physics: the $2 / d_{\text{int}}$ locality phase transition on a ~12-dimensional semantic manifold (~5 effective neighbors).
- **A graveyard of 78 pre-registered ideas:** We listed 400 ideas, pre-registered our predictions, and benchmarked 78 of them. **All nine** clever per-query or per-task gates lost. Every memory-pruning and Wilson-editing trick lost. Validation temperature scaling overfit and lost. What actually won? Extra information banks (a second encoder, character $n$-grams, token MaxSim, label spreading, shrunk whitening) and averaging instead of picking one winner—reaching **−0.0488 bits/label** over the SSLR reference via honest validation selection.
- **Instant continual learning & unlearning:** Dropping new examples into memory *without refitting* captures **52%** of a full retrain's gain; deleting forgotten examples raises their bits immediately at just 0.003 bits test cost.
- **Not just English text:** Transfers to **8 languages** (pooling + centring memory wins **24 / 24** parallel tasks by −0.082 bits; adding a translated bank wins **8 / 8** by −0.220 bits), **images** (4 / 4), **tabular data** (5 / 7), **GPT-2 kNN-LM** (−0.055 bits/token on legal text), and **TinyLM MoE routing** (−0.051 bpc).
- **Small frozen encoder vs. 35B LLM:** On 100 MTEB tasks, SSLR scores **0.506 bits/label** vs. **0.727** for few-shot Qwen4-35B (and **1.061** zero-shot).

---

## Choose your own reading adventure

New here? Start with **[STORY.md](STORY.md)**—it begins with a gentle, zero-jargon primer on linear regression vs. logistic regression vs. softmax, then tells the full story of how the project evolved and whether it stayed explainable to a common person.

| Document | Best for... |
|---|---|
| [STORY.md](STORY.md) | **Starting here:** plain-language intro, softmax vs. LR subtleties, how the project pivoted, and an honest explainability check |
| [research/paper.md](research/paper.md) | **The full scientific draft:** method, derivations, ablations, 100-task MTEB, multilingual, images, tabular, and LM results |
| [research/synthesis_2026-12-15.md](research/synthesis_2026-12-15.md) | **December 15 results:** exact full-grid BMA (`idea 720`), bank complementarity, fairness controls, and the $0.17$ derivation |
| [research/experiment_roadmap.md](research/experiment_roadmap.md) | **Holistic prioritized roadmap:** deduplicated priority ladder, Waves 0–4 dependency flow, go/kill gates, and experiment-generation rules |
| [FurtherImprovementThoughts.md](FurtherImprovementThoughts.md) | **Six-perspective deep dive:** ML Scientist, Senior Data Scientist, Linear Algebra, Creative Math, Differential Geometry, and 19 Axes of Scale |
| [research/idea_trials.md](research/idea_trials.md) | **Watching hypotheses live or die:** pre-registered predictions vs. measured bits across 78+ ideas |
| [DESIGN.md](DESIGN.md) | **The original vision ("the formalizer"):** bits as the one objective, DSL predictors, trusted kernel, and proof tiers |
| [ContrastiveSoftmax.md](ContrastiveSoftmax.md) | **The lab notebook:** early synthetic Bayes-floor runs, Banking77, NLU++, and the birth of SSLR |
| [RulesToCode.md](RulesToCode.md) | **Fuzzy rules & case law:** defaults, exceptions, precedent tables, and turning opaque behavior into auditable rules |
| [LUTNetworks.md](LUTNetworks.md) | **Differentiable lookup tables:** soft LUTs, unsharp masking in input space, and sparse composition |
| [research/search_status.md](research/search_status.md) | **Resuming the cluster:** current queue state and worker commands |
| [proto/](proto/README.md) | **Running the code:** MTEB, multilingual, kNN-LM, TinyLM, and synthetic prototypes |

---

## What's next

- Running the multi-bank BMA combinations (`500`–`506`) stacked with full-data refitting.
- Full two-part MDL bit accounting (charging honestly for stored labels and model grids).
- Returning to the original explainability mission: testing named concepts / sparse attributes at the perception boundary and measuring the exact "explainability tax" in bits, plus continuous signal prediction.

---

Licensed under the [Apache License 2.0](LICENSE).
