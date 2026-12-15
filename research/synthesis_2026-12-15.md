# Research Synthesis & Dump Audit (2026-12-15)

Pure-analysis audit of all existing dumps in `proto/results/ideas/` (including `0`, `90000`, `3120`, `2610`/`2611`, and the 25 BGE-only variants) and `proto/results/xp/`, plus code updates in `proto/ideas_combo.py`, `proto/ideas_cache.py`, and `proto/ideas_x.py`.

All Δ values are in **bits/label** (negative = better) against the low-C reference (`idea 0`), unless explicitly noted as against LR.

---

## 1. Exact Full-Grid Bayesian Model Averaging (`idea 720`): #3 overall at zero extra compute

The existing `proto/results/ideas/0/*.npz` dumps already store per-example validation and test probabilities for all 96 SSLR grid candidates and all 21 LR candidates. Computing the **exact Bayesian Model Average** (`τ = 1`, zero tuned hyperparameters, equal prior mass `1/2` on the SSLR family and `1/2` on the LR family, uniform `1/G` within each family):

| Model | BGE Δ vs ref | MiniLM Δ vs ref | Overall Δ (200 runs) | Better / 200 |
| --- | ---: | ---: | ---: | ---: |
| Top-5 SSLR average (`143`-style) | −0.0031 ± 0.0021 | −0.0011 ± 0.0009 | −0.0021 | 102 / 200 |
| Full-grid BMA (96 SSLR only, τ = 1) | −0.0044 ± 0.0033 | −0.0092 ± 0.0030 | −0.0068 | 107 / 200 |
| **Full-grid BMA (96 SSLR + 21 LR, τ = 1)** | **−0.0117 ± 0.0045** | **−0.0101 ± 0.0035** | **−0.0109 ± 0.0028** | **109 / 200** |

- **Rank among all 78 tested ideas (`research/idea_trials.md`):** `#3` overall — behind only two-encoder banks (`93`, `269`) and ahead of `270` MaxSim (`−0.0107`), `95` char n-grams (`−0.0102`), `69` stacking (`−0.0093`), `278` whitening (`−0.0092`), `234` label spreading (`−0.0070`), `141` 4-fold CV (`−0.0055`), and `72` 2-model BMA (`−0.0035`) — **with zero extra features, encoders, or fits**.
- **Eliminates every losing family against LR:** Overall gain over LR jumps by **+45%**, from `−0.0241` (143/200) to **`−0.0350 ± 0.0040` (149/200, sign `p = 2.5e-12`)**, and **not a single one of the 12 task families has a positive mean loss against LR**:

| Family (n runs) | ref − LR | BMA − ref | BMA − LR | BMA beats LR |
| --- | ---: | ---: | ---: | ---: |
| legal: Diversity (10) | +0.0652 | **−0.0765** | **−0.0112** | 5 / 10 |
| legal: SCDBP/SCDD (8) | +0.0159 | **−0.0165** | **−0.0006** | 4 / 8 |
| legal: ContractNLI (16) | −0.0122 | −0.0312 | −0.0433 | 7 / 16 |
| legal: LearnedHands (20) | −0.0090 | −0.0205 | −0.0294 | 18 / 20 |
| legal: other (18) | −0.0399 | −0.0144 | −0.0543 | 13 / 18 |
| legal: OPP115 (10) | −0.0241 | −0.0033 | −0.0274 | 9 / 10 |
| sentiment/emotion (18) | −0.0203 | −0.0030 | −0.0234 | 17 / 18 |
| topic: other (12) | −0.0744 | −0.0024 | −0.0768 | 12 / 12 |
| legal: CUAD (46) | −0.0198 | −0.0024 | −0.0222 | 32 / 46 |
| other (4) | −0.0018 | +0.0011 | −0.0008 | 2 / 4 |
| toxicity (8) | −0.0015 | +0.0016 | +0.0000 | 4 / 8 |
| topic: Wikipedia chemistry (30) | −0.0692 | +0.0031 | −0.0661 | 26 / 30 |

Implemented as `full_bma` (`720`) in `proto/ideas_cache.py`.

---

## 2. Winning-Bank Complementarity, Diagnosis of `500–502`, and Validation-Selected Bank Portfolios

### 2.1 Why `269` hurts BGE (and why `500–502` need `503–506`)

Comparing `269` (concatenated LR `[x_bge, x_minilm] / √2` + 2 banks) directly against `93` (own-encoder LR + 2 banks):

- **MiniLM:** `269 − 93 = −0.0099 ± 0.0030` (74/100, `p = 1.7e-6`) — adding BGE to MiniLM's LR helps.
- **BGE:** `269 − 93 = +0.0171 ± 0.0048` (40/100, `p = 0.057`) — concatenating weaker MiniLM features into BGE's LR actively degrades BGE's linear hyperplane, especially on **Diversity (`+0.1317`, `269 = +0.1836` vs `93 = +0.0519`)**, `legal: other (+0.0347)`, `OPP115 (+0.0226)`, `ContractNLI (+0.0183)`, and `LearnedHands (+0.0139)`. Even on **validation**, `269` is already worse than `93` on BGE (`+0.0047` mean; `+0.10` to `+0.20` on Diversity 1/3/4/5).

Because `500–502` in `proto/ideas_combo.py` build unconditionally on `269`'s concatenated LR, omit `278` (shrunk whitening), and force up to 65 columns to share one `Σ|c| ≤ T` budget, they inherit both BGE's concat-LR penalty and shared-`c` dilution.

### 2.2 Complementarity and honest validation-selection (`val-pick`) across banks

Across the 100 tasks, the five main winning bank ideas (`93`, `270`, `95`, `234`, `278`) are highly complementary:

- **`278` (shrunk whitening)** is **strongly negatively correlated** on BGE with `93` (`r = −0.51`), `269` (`r = −0.66`), `95` (`r = −0.44`), and `234` (`r = −0.29`), because it rescues templated legal tasks (`Diversity −0.251`) where other banks stall or lose.
- **`234` (label spreading)** is nearly orthogonal to `270` (`r = +0.09`) and `95` (`r = +0.12`) on BGE, negatively correlated with `93`/`95`/`270` on MiniLM (`r = −0.13` to `−0.22`), and is the **#1 single bank on 39/100 BGE tasks** (12/15 Wikipedia chemistry).
- **Per-task oracle** over `{0, 93, 270, 95, 234, 278}`: `−0.0407` on BGE (ref is best on only 4/100), `−0.0788` on MiniLM (ref is best on 2/100).

Pure **validation-only selection (`argmin val_bits`, zero test leakage)** across the already-computed single-bank models climbs monotonically as each bank is added:

| Validation pool | BGE Δ vs ref | BGE better/worse (`p`) | MiniLM Δ vs ref | MiniLM better/worse (`p`) |
| --- | ---: | --- | ---: | --- |
| `{0, 93}` | −0.0054 ± 0.0019 | 38 / 18 (`0.01`) | −0.0475 ± 0.0085 | 73 / 5 (`1.5e-16`) |
| `{0, 93, 95}` | −0.0106 ± 0.0029 | 47 / 22 (`0.0035`) | −0.0492 ± 0.0087 | 76 / 11 (`4.2e-13`) |
| `{0, 93, 95, 270}` | −0.0135 ± 0.0045 | 47 / 26 (`0.019`) | −0.0582 ± 0.0095 | 78 / 11 (`1.4e-13`) |
| `{0, 93, 95, 270, 234}` | −0.0161 ± 0.0047 | 62 / 23 (`2.8e-5`) | −0.0625 ± 0.0094 | 85 / 10 (`5.8e-16`) |
| `{0, 93, 95, 270, 234, 278}` | −0.0270 ± 0.0071 | 65 / 27 (`9.3e-5`) | −0.0640 ± 0.0103 | 83 / 13 (`1.2e-13`) |
| **`{0, 93, 269, 95, 270, 234, 278}`** | **−0.0278 ± 0.0070** | **69 / 26 (`1.2e-5`)** | **−0.0698 ± 0.0104** | **82 / 14 (`7.2e-13`)** |

Overall 200-run gain of `val-pick` over the reference: **`−0.0488` bits/label (151/191)** — or **`−0.0426` vs BGE LR (−8.2%)** and **`−0.1032` vs MiniLM LR (−16.7%)** — turning Diversity into a massive win (`−0.286` BGE, `−0.250` MiniLM) by automatically picking `278` (4/5) and `270` (1/5).

### 2.3 New combination ideas implemented in `proto/ideas_combo.py`

Keeping `500–502` untouched, four follow-up ideas are now implemented in `proto/ideas_combo.py`:

- **`503` (`combo_own_lr`):** `93 + 95 + 270 + 234` (same 4 banks as `502`, own-encoder LR instead of `269`'s concatenated LR).
- **`504` (`combo_per_bank`):** `503` with a **per-bank excess-surround penalty** `R·(Σc − 1)² + Σ_b (Σ_{j∈b}|c_j| − T·|Σ_{j∈b} c_j|)²`, which reduces exactly to the reference penalty when one bank dominates and shrinks unused banks to zero.
- **`505` (`combo_portfolio_bma`):** Exact two-level full-grid BMA (`τ = 1`, `a = 0.003`) over LR + the 7 specialized winning bank families (`ref`, `93`, `269`, `95`, `270`, `234`, `278 ε ∈ {1, 0.1}`).
- **`506` (`combo_all_bma`):** Exact full-grid BMA (`τ = 1`, `a = 0.003`) uniting per-bank multi-bank SSLR (`504-own` and `504-cat`) with plain LR and `278` shrunk whitening.

---

## 3. Unreported Finished Experiments

### 3.1 BGE Ablations (`3100–3112`) — The Surround–LR Interaction

All 100 BGE tasks are complete (`Δ = ablated − reference`; positive = component helps):

| Idea | Component removed | Δ ± SE | Helps on | Sign `p` |
| --- | --- | ---: | ---: | ---: |
| `3210` | Readings (LR alone) | +0.0148 ± 0.0059 | 72 / 100 | 1.3e-5 |
| `3100` | Linear part (readings + bias only) | +0.0357 ± 0.0076 | 85 / 100 | 4.8e-13 |
| `3101` | Negative surround (`c ≥ 0`) | +0.0019 ± 0.0052 | 61 / 100 | 0.035 |
| `3102` | Backoff (`a = 1e-9`) | +0.0130 ± 0.0050 | 58 / 100 | 0.13 |
| `3103` | Low-C sweep (`C ≥ 10` only) | +0.0075 ± 0.0034 | 60 / 100 | 0.057 |
| `3110` | Linear part **and** negative surround | **+0.1108 ± 0.0099** | **93 / 100** | **2.7e-20** |
| `3111` | Negative surround **and** backoff | +0.0083 ± 0.0059 | 61 / 100 | 0.035 |
| `3112` | Linear part **and** backoff | +0.0442 ± 0.0087 | 75 / 100 | 5.6e-7 |

**Key mechanism:** Removing the negative surround *without* LR (`3110 − 3100`) costs **`+0.0751` bits/label (helps on 90/100 tasks: 23/23 CUAD, 15/15 Wiki chem, 9/9 sentiment, 8/8 ContractNLI, 6/6 topic:other)**. Adding LR absorbs most of the global smooth-background surround, leaving `+0.0085` (61/95) on non-Diversity tasks while **on Diversity (`n = 5`), `c ≥ 0` beats signed `c` by `−0.1226` bits/label (5/5)** and validation already prefers `c ≥ 0` on all 5 Diversity tasks.

### 3.2 Sensitivity Curves (`3120`) & Grid Halving (`90000`)

Across 100 BGE tasks (`3120`), mean test bits are nearly flat across a 100× range of backoff `a` and a 4× ladder shift:

| Backoff `a` | shift ×0.5 | shift ×1 | shift ×2 |
| ---: | ---: | ---: | ---: |
| `0.0003` | 0.5073 | 0.5060 | 0.5065 |
| `0.003` | 0.5056 | **0.5041** | 0.5074 |
| `0.03` | 0.5080 | 0.5061 | 0.5054 |

Checking `90000` (200 runs), fixing `a = 0.003` alone (cutting the grid from 96 to 48 -> 2× faster) gives **`−0.0022 ± 0.0030` on BGE** and **`+0.0003 ± 0.0008` on MiniLM**.

### 3.3 Universality of `τ_peak / d1 ≈ 0.17` & Non-Text / Held-Out Domains (`2610`/`2611`)

- **Frozen text encoders (19 encoders, 11× range in `d1` from `0.094` to `1.011`):** every single one has median `τ_peak / d1 ∈ [0.151, 0.228]`.
- **Images (`img`, 4 datasets):** ref beats LR on **4/4** (`Δ = −0.0354`: `cifar100_coarse −0.0978`, `fashion_mnist −0.0286`, `beans −0.0117`, `cifar10 −0.0033`), median `τ_peak / d1 = 0.197`.
- **Tabular (`tab`, 7 datasets):** ref beats LR on **5/7** (`Δ = −0.1649`: `letter −0.5739`, `vowel −0.5456`, `segment −0.0676`), median `τ_peak / d1 = 0.332` (lower intrinsic dimension).
- **Supervised fine-tuned MiniLM (`minilm_ft`, 100 tasks):** `τ_peak / d1` doubles to **`0.362`** (tighter pure clusters support wider kernels); readings on `minilm_ft` (`0.5727`) beat both the fine-tuned classifier head `322` (`0.5830`, `Δ = −0.0103`) and frozen MiniLM ref (`−0.0118`), while `minilm_setfit` (`0.5303`, `Δ vs LR = −0.0191`, 71/100) still benefits strongly from readings.
- **Quantization (`minilm_fp16` / `minilm_int8`):** `fp16` costs only `+0.0015` (`τ/d1 = 0.181`); `int8` costs `+0.0145` (`τ/d1 = 0.173`).
- **30 held-out LegalBench tasks (`new` / `new_minilm`):** BGE `Δ = +0.0065` (15/30), MiniLM `Δ = −0.0048` (22/30, `p = 0.016`); `τ_peak / d1 = 0.168` (BGE) and `0.183` (MiniLM). All 30 held-out tasks are LegalBench (including hard templated tasks `PROA`, `SCDBPVerification`, `Diversity2`).

### 3.4 Language Models, Streaming, Continual Learning, Unlearning, Few-Shot (`proto/results/xp/` & variants)

- **Multi-scale kNN-LM (`xp/knnlm`, GPT-2 small, 200k stored tokens):**
  - `legal`: LM `4.7790` → standard kNN-LM (`τ = 0.17·d1`) `4.6592` (`−0.120`) → **signed multi-scale `361` `4.6042` (`−0.055` vs kNN-LM)** → gated `364` `4.6003`. Non-negative `363` collapses to `4.7680` (`+0.164` worse than signed!), directly confirming the ablation finding that negative surround is critical without a learned linear head.
  - `wiki`: LM `5.0324` → kNN-LM `4.9837` → **signed `361` `4.9499` (`−0.034` vs kNN-LM)** → gated `364` `4.9470`; non-negative `363` `4.9903`.
- **TinyLM (`xp/tinylm`):**
  - `378_moe_multi` (`1.4555` bpc) beats `378_moe_single` (`1.5061`) by **`−0.0506` bpc**.
  - `365_multi_temp` improves LM (`1.5031` vs `1.5121` base) while preserving associative recall (`0.9965` vs `0.9995`), whereas differential attention (`366_diff`, `1.4924` bpc) collapses associative recall to **`0.1135`**.
  - GPT-2 attention (`368`): median `τ / d1` is `0.188` (layer 0), `0.155` (layer 1), `0.186` (layer 11).
- **Streaming with ageing (`220_stream.json`, n = 31,743):** ageing window `H = 500` achieves **`0.6198`** vs LR **`0.6781`** (`−0.0583`), while unaged memory `H = None` degrades to `1.2067` under temporal drift.
- **Continual memory (`217`, 100 tasks):** adding the second half to memory *without refitting* moves bits from `0.5996` → `0.5653`, capturing **51.7% (median)** of the full refit gain (`0.5149`) with zero training.
- **Unlearning (`218`, 100 tasks):** removing forget-set examples from memory raises their code length from `0.2390` → `0.2943` (median `0.0010` → `0.1337`; full retrain `0.5423`) with negligible test cost (`0.5149` → `0.5179`, better than full retrain `0.5332`).
- **Open-set (`215`, 17 tasks):** `ref_maxprob` (`1.2966`) and `density` (`1.3060`) both beat `lr_maxprob` (`1.4163`).
- **Active learning (`238`, 99 tasks):** `random` (`0.6903`) beats both `lr_margin` (`0.7237`) and `reading_entropy` (`0.7309`) in bits/label.
- **LLM few-shot (`336`, Qwen4-35B, 100 tasks):** calibrated `0.7272` vs ref `0.5057` (`+0.2215`, LLM wins 15/100; improves on zero-shot `335` at `1.0608`, 6/100).
- **Learning curves & few-shot (BGE, 100 tasks):** ref vs LR is `+0.0008` at 8/class (`2070` vs `2071`), `−0.0130` at 32/class (`2072` vs `2073`), `−0.0141` at `n = 100` (`2010` vs `2011`), `−0.0116` at `n = 300` (`2012` vs `2013`), `−0.0148` at full `n ≈ 750`.
- **Batched refit (`1320`, `1330`, BGE 100 tasks):** `1320` (refit on stored+val) `−0.0205 ± 0.0040` (74/100); `1330` (val in memory) `−0.0100 ± 0.0024` (71/100).
- **Queued MiniLM runs (`128`, `159`, `161`):** `128` (`+0.0014 ± 0.0018`, 50/100) and `159` (`+0.0014 ± 0.0017`, 52/100) are neutral on MiniLM; `161` is at 26/100 (`+0.0158 ± 0.0073`, 14/26).

---

## 4. Bug Caught & Unchecked `idea_notes.md` Hypotheses Verified

- **Bug fixed in `proto/ideas_x.py` (`2600` `zero_shot_start`):** When `label_bank(t)` saw uninformative label names (66/100 tasks), it fell back to `ref_cands(t)`, which loaded the cached *full-dataset* reference instead of refitting on the 8-per-class subsampled `t` (producing a spurious `−0.1590` artifact). Fixed via an explicit `fallback` argument. On the **34 tasks with informative label names** where `2600` genuinely ran on 8/class, label names still win cleanly: **`−0.0452` (26/34, `p = 0.0029`)** (`DBpedia −0.225`, `WikipediaChemFields −0.211`, `YahooAnswers −0.203`).
- **`67` (peak floor) on cold-peak tasks (checked via `90000`):** Of 25 runs with `τ_peak < 0.1·d1`, `67` **wins 12/15 non-Diversity cold-peak runs (`−0.0256`)** while losing **`+0.171`** on BGE Diversity 1/3/4/5 — confirming cold peaks are noise elsewhere but real template-difference signal on Diversity.
- **`154` (LOO backoff):** Picks `a = 0.001` on 85% (BGE) / 84% (MiniLM), disagreeing with validation on 43% / 52% of tasks, yet test Δ on disagreeing tasks is `−0.0007` (BGE) / `+0.0005` (MiniLM) — proving backoff choice between `0.001` and `0.003` is flat.
- **Validation overfitting vs underfitting (MiniLM):** `293` (temp scaling: val `−0.0118` on 95/100 → test `+0.0232`), `122` (finer C grid: val `−0.0053` on 73/100 → test `+0.0095`), and `10` (prune levels: val `−0.0013` → test `+0.0073`) are confirmed validation overfitting; `11` (explicit anchors: val `+0.0088`) and `157` (default-first: val `+0.0358`) already lose on validation.
- **`123` (joint random search):** Wins specifically when picking smaller `C_c` (median `0.064` BGE / `0.090` MiniLM on wins vs `0.222` / `0.340` on losses).
- **`2350` (LOO prior audit, BGE 100 tasks):** `Δ = −0.0006 ± 0.0015` (46/100) — confirms no meaningful self-label leakage through the backoff prior `π`.

---

## 5. Additional Theoretical & Empirical Results (Session Continuation)

- **Idea 381 (Derivation of the `0.17` ratio):** Under a local Poisson manifold of intrinsic dimension $d_{\text{int}}$ with squared distance $d = r^2$, $\mathbb{E}[d_{(k)}]/\mathbb{E}[d_1] \approx k^{2/d_{\text{int}}}$, so the exponential kernel weights decay as a power law $w_{(k)} / w_{(1)} \approx k^{-\gamma}$ with $\gamma = 2 / (\alpha\, d_{\text{int}})$, where $\alpha = \tau / d_1$. The critical threshold $\gamma = 1$ ($\alpha = 2 / d_{\text{int}}$) separates the local regime ($\gamma > 1$) from the melted/global regime ($\gamma < 1$). For frozen text embeddings ($d_{\text{int}} \approx 12$), $2/d_{\text{int}} = 0.167$ ($N_{\text{eff}} \approx 5$ at $\alpha = 0.170$). Measured TwoNN $d_{\text{int}}$ confirms the direction across regimes: `pair` ($d_{\text{int}} = 32\text{–}44 \Rightarrow \tau/d_1 = 0.105$), `tab` ($d_{\text{int}} = 2\text{–}11$, median $\approx 6 \Rightarrow \tau/d_1 = 0.332$), `img` ($d_{\text{int}} = 14\text{–}23 \Rightarrow \tau/d_1 = 0.197$), and `minilm_ft` (fine-tuning reduces $d_{\text{int}}$ from $18.7 \to 14.3$ and raises cluster purity $\Rightarrow \tau/d_1 = 0.362$).
- **Full-Grid BMA decomposition & LOTO Empirical Bayes prior (`0/*.npz`, 200 runs):**
  - Pure Jensen/ensemble gain (`BMA − E_w[bits]`): `−0.0146` (BGE), `−0.0212` (MiniLM); median effective ensemble size `N_eff = 40.9` (BGE) / `34.3` (MiniLM); mean posterior `w_ref = 0.668` (BGE) / `0.636` (MiniLM); 95th-percentile per-example bits improve by `−0.0234` (BGE) / `−0.0605` (MiniLM).
  - Adding a leave-one-task-out Empirical Bayes prior over the 117 grid candidates (0.8 LOTO mean posterior + 0.2 uniform family prior) improves `720` further to **`−0.0133 ± 0.0043` on BGE (61/100, `p = 0.035`)** and **`−0.0118 ± 0.0036` on MiniLM (59/100, `p = 0.089`)** — **`−0.0126 ± 0.0028` overall (120/200, sign `p = 0.0056`)**.
- **Idea 309 (Pre-registered gain predictor on 30 held-out LegalBench tasks):** Evaluating `analyses.md` §308's saved linear rule (`Δ_pred = −0.2393 − 0.0067·acc1 + 0.2955·cos1`) on `new` (BGE) gives Spearman `ρ = +0.018` (`pred < 0` tasks average `+0.0038`, `pred >= 0` average `+0.0127`; gated `+0.0027`), and on `new_minilm` gives `ρ = +0.201` (gated `−0.0034` vs `−0.0048` ungated). On pure LegalBench tasks, training-half 1-NN statistics do not predict gain reliably; validation likelihood (BMA) does.
- **Fairness control (`721`, full-grid LR-BMA) & BMA combination ablations (`0/*.npz`, 200 runs):**
  - Giving plain LR the exact same full-grid BMA over its 21 $C$ values (`lr_bma`, `721`) improves LR by `−0.0122 ± 0.0030` (`0.5210 → 0.5128` BGE, `0.6179 → 0.6018` MiniLM), yet full-grid SSLR+LR BMA (`720`) still beats `721` by **`−0.0228 ± 0.0026` bits/label (`151/198` non-tied, `p = 6.4e-14`)** (`−0.0183 ± 0.0030` BGE `74/99`, `−0.0273 ± 0.0043` MiniLM `77/99`) — a 41% SE reduction relative to single-setting SSLR vs LR.
  - Exact $\tau = 1$ BMA (`−0.0109` vs ref) beats validation-tuned alternatives on the same 117 candidates: LOO Safe-Bayes tempering (`−0.0086`), MLE EM stacking (`−0.0085`), and Dirichlet-prior EM stacking (`−0.0056` to `+0.0307`). Exact 1D Jeffreys-prior Bayesian mixture between within-family SSLR-BMA and LR-BMA (`723`) scores `−0.0111 ± 0.0028` (`152/198` vs LR).
  - Half-grid BMA fixing `a = 0.003` (`722`, 48 SSLR + 21 LR, 2× faster training) achieves **`−0.0100 ± 0.0028` vs ref** (`−0.0341` vs LR and `−0.0220` vs LR-BMA, `152/198` on both), directly validating `a = 0.003` in `505`–`506`.
- **Additional bugs & queue hardening fixed:**
  - `proto/ideas_x.py` (`label_embeddings`): fixed CUDA/float64 default-device crash inside `SentenceTransformer(..., device="cpu")` that blocked all MiniLM runs of `241` and `242`.
  - `proto/ideas_s4.py` (`margin_gate`, `31`): handled `K = 1` (`SDSEyeProtectionClassification.v2`), fixing the `IndexError` on `s[:, -2]`.
  - `proto/ideas_e2.py` (`platt_isotonic`, `294`): fixed `torch.Generator()` device mismatch under `--device cuda`.
  - `proto/ideas_combo.py`: exempted 1-column banks (`L == 1`, i.e. `234`) from the `per_bank_penalty` excess-surround shrinkage when `T > 0`, and merged `278(ε=1)` and `278(ε=0.1)` into one equal-prior family (`_merge_bma_families`) in `505`–`506`. Added `503–506` to `proto/results/ideas/queue.txt`.
  - `proto/ideas_queue.sh`, `aux_queue.sh`, `ml_queue.sh`: replaced `ls results/ideas/*/*.json` (already at 1.86 MB / 2.0 MB Linux `ARG_MAX`) with `find results/ideas -maxdepth 2 -name '*.json'`, and fixed `ideas_summary.py`'s `VARIANT` existence check.
