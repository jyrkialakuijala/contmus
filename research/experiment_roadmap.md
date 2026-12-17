# Holistic Experimentation Roadmap (`contmus`)

*Lifts, deduplicates, and prioritizes all six perspectives and nineteen scale axes from [FurtherImprovementThoughts.md](../FurtherImprovementThoughts.md) (ML Scientist, Senior Data Scientist, Linear Algebra Mathematician, Creative Research Mathematician, Differential & Riemannian Geometer, and Cross-Disciplinary Scale-Axis Synthesis) against live benchmark results ([idea_trials.md](idea_trials.md), [synthesis_2026-12-15.md](synthesis_2026-12-15.md)) to guide all further experimentation.*

---

## 1. Executive Synthesis: Six Convergent Levers Across All Six Perspectives

Stripping away disciplinary vocabulary across the 774-line review in [FurtherImprovementThoughts.md](../FurtherImprovementThoughts.md), the six perspectives converge on **six root bottlenecks**—each backed by direct empirical evidence from `proto/results/`:

| # | Root bottleneck | Empirical proof in `contmus` | Convergent solution family |
| --- | --- | --- | --- |
| **1** | **Ill-conditioned Laplace inversion + 25% split waste** *(Parts I, III, VI)* | 16-level reading block has $\kappa \sim 10^8\text{–}10^{14}$; `9999` lone fits overfit by `+0.012` (Tikhonov semi-convergence); holding out 25% val costs `−0.020` (`1320`) + `0.024` selection regret. | Exact hyperplane $c = \frac{1}{L}\mathbf{1} + Q\theta$ + convex Sobolev/RG smoothness (`600`), full-data exact ALO BMA (`605`), dual row-space reduction ($n < d$), Schur-Newton + exact Laplace Occam factor $\gamma_{\text{eff}}$. |
| **2** | **Fixed-$\tau$ & ambient-sphere geometry defects** *(Parts I, III, IV, V, VI)* | `278` wins *Diversity* (`−0.251`) but anti-correlates ($r = -0.51\text{ to }-0.66$) with topic banks and blows up unseen $n < d$ nullspace; ordinary softmax drifts toward majority hubs ($2\nabla \log \rho$); fixed $\tau$ ignores local $d_{\text{int}}(x)$ and tree curvature. | Nullspace-safe $\Sigma$/$\Sigma_W$ whitening (`602`), **scale-dependent whitening** $M_{\text{safe}}(\tau)$ (`606`, `607`), **Coifman–Lafon $\alpha$-normalization** (`608`), **Entropy-Matched $N_{\text{eff}}$ ladder** (`609`), **Pullback Fisher–Rao metric** (`610`), **OOF $W$-subspace** (`603`), **Tweedie residual** (`611`), and **Poincaré hyperbolic / Ricci flow** (`613`, `614`). |
| **3** | **Concentration Paradox & unbounded $\log(0)$ veto** *(Parts I, II, IV, VI)* | Best 10% of queries carry 126% of bit savings while 50% lack close precedents and pay a small tax; **all 9** learned gates on $c$ overfit and lost; pure e-geodesic $\log p$ is brittle to mislabelled precedents. | Zero-parameter **LR-backed Dirichlet / continuous PPM** (`601`), **tempered $q$-log readings** ($\ln_q$, `612`), two-axis uncertainty (novelty vs. ambiguity) abstention, and **test-time escalation + memory write-back**. |
| **4** | **Transductive/bloat ceiling vs. strictly inductive 80/20 production** *(Parts I, II, III, V)* | `508` (strictly inductive portfolio BMA, no `234`) already hits **`−0.0265` on BGE (100/100, macro `−0.0354`, `−0.0413` vs. LR)** while naive concat `500` loses (`+0.0144`), proving product-manifold heat-kernel theory (§33). Yet `234` is batch-only and enterprise data has label noise, group/time splits, and tabular metadata. | Strictly inductive **Nyström / Chebyshev graph diffusion** (`604`), single-encoder **80/20 production stack** (`722` + `95` + `606`/`607` + `220`), **real-world DS stress suite** (noise, group/time splits, cost KPIs, text+tabular), and `ScaleSpaceClassifier` package. |
| **5** | **10× higher leverage inside Foundation Models & large-$N$ memory** *(Parts I, IV, VI)* | Negative surround is far bigger without a linear head: GPT-2 kNN-LM (`361` `−0.055`), TinyLM MoE (`378` `−0.051`), and **Multi-Temp Attention (`365`) preserves `0.997` recall where Differential Attention (`366`) collapses to `0.114`** (proved by shared-$QK^\top$ monotonicity theorem, §25). | **Entropy-matched multi-temp attention** (recall + $4\times\text{–}16\times$ length extrapolation), **ageing multi-scale kNN-LM** (`361`+`220`), larger-scale **multi-temp MoE**, and **horizon-only / ANN-sharp + prototype-surround** scaling to $N = 10^5\text{–}10^7$. |
| **6** | **Reuniting with `DESIGN.md`: online MDL, verifiable rules & continuous signals** *(Parts I, IV, V, VI)* | Hardening blew up by 0.5–9.4 bits (missing $\tau$ factor in tropical limit); naive two-part MDL (`½ log₂ n`) gave 23.7 bits; dense BGE lost layperson explainability; continuous signals remain untested. | **Online Switching-BMA** over ageing horizons (minimax regret, §26), **Tropical Free-Energy hardening** ($\Phi_k = -\tau \log p_k$, §24), **Depth-$k$ symbolic predicate bank** (Levin complexity, §38), **Matryoshka SAE "Explainability Tax"**, and **counted-Gaussian continuous soft LUTs** + tangent-bundle local-linear smoothing (§33). |

---

## 2. Unified Priority Ladder (Tiers P0 → P3, Waves 0 → 4)

Every high-leverage proposal across Parts I–VI ranked by **expected information gain / implementation effort** with explicit **Go / Kill decision gates**:

### Wave 0 — Live Verification & Reference Anchor *(P0: Running Now)*
| Rank | ID(s) | Experiment | Track | Status | Live result / Go–Kill gate |
| --- | --- | --- | --- | --- | --- |
| **0.1** | `325`–`3400`, `321`/`3211`, `721`, `confirm_splits.py` | **Track D external baselines + BMA parity + fresh splits `1–3`** *(Part I §8)* | D | **Track D 100% done (200/200 each)**; `confirm_splits.py` next | `720` beats every single-encoder baseline tested: `−0.0228` vs. LR-BMA, `−0.0250` vs. SVM-BMA (`3270`), `−0.0281` vs. kNN-LR-BMA (`3250`), `−0.0237` vs. Bagged LR-BMA (`3400`), `−0.1315` vs. MLP-BMA (`3320`), `−0.1422` vs. HistGBT-BMA (`3211`), `−0.1550` vs. Laplace LR-BMA (`3380`). |
| **0.2** | `507`, `508`, `500`–`506` | **Inductive vs. transductive multi-bank portfolios** *(Parts I, II §11, V §33)* | B / C | **BGE 100/100 done** (`507` MiniLM 69/100) | **Validated on BGE (100/100):** `500` (`+0.0119`) $\to$ `501` (`+0.0051`) $\to$ `502` (`+0.0002`) $\to$ `503` own-LR (`−0.0163`) $\to$ `504` per-bank (`−0.0186`) $\to$ `507` inductive (`−0.0117` BGE / `−0.0619` MiniLM on 69) $\to$ **`508` inductive BMA (`−0.0265`, macro `−0.0354`)** $\to$ **`505` full BMA (`−0.0302`, macro `−0.0375`)** $\to$ **`506` all-BMA (`−0.0358`, macro `−0.0426`, 74/99, $p=8.5\cdot 10^{-7}$)**. |

### Wave 1A — Implemented & Running Track A Core Breakthroughs *(P0: `600`–`607` in `ideas_next.py`)*
| Rank | ID(s) | Experiment | Source | Live BGE (100/100) verdict & Go / Kill status |
| --- | --- | --- | --- | --- |
| **1.1** | `600`, `605` | **Sobolev convex hyperplane `c` (`600`) + Full-data exact ALO BMA (`605`)** | I §3, III §16, §19 | **`600` BGE done (`+0.0029 ± 0.0050`, 50/99, *Diversity* `−0.0635` 4/5):** neutral vs. `0` while **eliminating the `+0.013` lone-fit `9999` overfitting gap** under strict convexity — validates the foundation for `605` (queued). |
| **1.2** | `602`, `606`, `607` | **Nullspace-safe $\Sigma$/$\Sigma_W$ whitening (`602`) + Scale-dependent whitening $M_{\text{safe}}(\tau)$ (`606`, `607`)** | I §4, III §17 | **`602` BGE done (`−0.0037 ± 0.0147`, macro `−0.0137`, *Diversity* `−0.2522` 5/5):** strong macro win, slightly behind `278` (`−0.0132`) due to val-best selection noise over 6 configs (confirms whitening configs need exact BMA, not `argmin`). `606`/`607` queued. |
| **1.3** | `601` | **LR-backed hierarchical Dirichlet / continuous PPM** | I §2 | **`601` BGE done (`+0.0013 ± 0.0089`, macro `−0.0033`):** beats `721` (`+0.0066`) and `3250` (`+0.0140`) cleanly, and **wins every hard legal family** (*Diversity* `−0.1229` 5/5, *LearnedHands* `−0.0238`, *ContractNLI* `−0.0148`, *SCDBP* `−0.0144`) while trailing on topics (`+0.026`–`+0.047`) — strong anti-correlated BMA partner for `720`. |
| **1.4** | `603`, `604` | **OOF $W$-subspace bank (`603`) + Strictly inductive Nyström diffusion bank (`604`)** | I §4, III §18 | **`603` BGE done (`+0.0320 ± 0.0112`, 30/99) — KILL:** unnested shared-`c` double-counting of LR logits hurts CUAD (`+0.061`) & ContractNLI (`+0.068`) despite *Diversity* (`−0.040`). `604` running (29/100 BGE, macro `−0.0074`). |

### Wave 1B — Implemented & Queued Zero-/Low-Param Mathematical Quick Wins *(P1: `608`–`614` in `proto/ideas_wave1b.py`)*
*Highest ROI ideas from Parts IV–VI—each takes 5–40 lines of Track A code with 0–1 hyperparameters:*

| Rank | Planned ID | Experiment | Source | Why P1 (ROI) & Go / Kill gate |
| --- | --- | --- | --- | --- |
| **1.5** | `608` | **Coifman–Lafon $\alpha$-anisotropic normalization** ($\tilde{K}_\tau = K_\tau / q_\tau(x_i)^\alpha$, $\alpha \in \{0.5, 1.0\}$) + Sinkhorn bistochastic kernel | V §28 | **2 lines of code, 0 learned params.** Cancels $2\langle\nabla\log\rho, \nabla f\rangle$ hub drift where CSLS (`88`) failed. **Go:** gains on imbalanced/rare-class families without hurting balanced tasks. |
| **1.6** | `609` | **Entropy-Matched ($N_{\text{eff}}$) Universal Scale-Space Ladder** ($H(w(x;\tau_j(x))) = \ln N_{\text{eff}, j}$, 6 Newton steps) | IV §23 | **0 learned params, triple invariance** (encoder scale + local density + local $d_{\text{int}}(x)$). **Go:** universal peak at $N_{\text{eff}} \approx 5$ across BGE/MiniLM/`tab`/`img`/`minilm_ft`, beating fixed $\tau_j$ on `varscale` and mixed-$d_{\text{int}}$ tasks. |
| **1.7** | `610` | **Pullback Fisher–Rao Metric Bank** ($d_{\text{pull}}^2 = (1-\beta)d_{\text{chord}}^2 + \beta\, d_{\text{FR}}^2(p_{\text{LR}}(x), p_{\text{LR}}^{\text{oof}}(x_i))$) | V §30 | **1 scalar $\beta$, zero metric overfitting.** Stretches space orthogonally to LR decision boundaries while collapsing $\ker(W)$ boilerplate. **Go:** beats `603` / `0` on *Diversity*, *ContractNLI*, *SCDBP*. |
| **1.8** | `611` | **Tweedie Denoising Residual Bank** ($r(x;\tau) = x - \sum_i w_i(x;\tau) x_i$) | VI §37 #12 | **Zero training:** reuses existing kernel weights to subtract local neighborhood boilerplate and form a deviation bank. **Go:** positive gain on templated legal tasks (*Diversity*, *CUAD*) alongside `0`. |
| **1.9** | `612` | **Tempered $q$-Log Reading ($\ln_q$, $q \in \{0.90, 0.95, 1.0\}$)** | IV §22 | Bounds the $-\infty$ veto of $\log p$ on mislabelled neighbors. **Go:** neutral on clean MTEB, beats $q = 1$ cleanly under 10–20% label noise (`620`). |
| **1.10** | `613`, `614` | **Gromov $\delta$-hyperbolicity diagnostic + Poincaré Hyperbolic Bank ($\mathbb{H}^d_c$)** (`613`) & **2-step Unsupervised Forman/Ollivier–Ricci Flow** (`614`) | V §31, §32 | **Go:** `613` gains specifically on lowest-$\delta$ hierarchical families (WikiChem, ArXiv, DBpedia, Banking77); `614` improves folded legal/topic manifolds without label leakage. |

### Wave 2 — Champion Composition, Real-World DS Stress Suite & Fast Solvers *(P1–P2)*
| Rank | Planned ID | Experiment | Source | Falsifiable hypothesis & Go / Kill gate |
| --- | --- | --- | --- | --- |
| **2.1** | `615`, `616` | **Single-Encoder Track A Champion (`615`) & 80/20 Production Stack (`616`)** | I, II §11, III | Stack the Wave 1 winners (e.g., `605` ALO-Sobolev BMA + best of `602`/`606`/`607`/`608`/`609`/`610` + `604`, plus `95` char $n$-grams for `616`). **Go:** decisively beats `720` (`−0.0109`) on a single frozen encoder with <1 ms single-query CPU serving. |
| **2.2** | `620`–`623` | **Real-World DS Stress Suite:** (a) 5/10/20% label-noise curves + LOO `.audit_labels()`; (b) group/contract & chronological splits; (c) business-KPI & worst-slice report (1:5/1:20/1:50 asymmetric costs, PR-AUC); (d) **hybrid text + structured-tabular multi-bank** vs. LightGBM + embeddings | II §10, §14 | **Go:** quantifies true enterprise robustness, verifies whether `612` ($q$-log) or `720` resists label poisoning, tests IID-pooling optimism on CUAD/ContractNLI, and validates SSLR on mixed text+tabular data. |
| **2.3** | `630` | **Dual Row-Space Reduction ($n < d$) + Schur-Newton + Exact Laplace Occam Factor ($\gamma_{\text{eff}}$)** | III §17, §19 | **Go:** ≥5× faster convergence to $10^{-12}$ on high-$d$ / multi-encoder tasks, and replaces crude `½ log₂ n` MDL (`23.7` bits) with realistic effective-DoF MDL accounting. |
| **2.4** | `631` | **Asymmetric Kerr Skew-Symmetric Bank ($x^\top \Omega y$, rank 2–4) & Antithetic Mirrored Banks** | VI §38 #16, #18 | **Go:** improves directed/entailment tasks (*ContractNLI*) and temporal streams (`220`) where symmetric cosine $x^\top y$ is structurally blind. |

### Wave 3 — High-Ceiling Bets Outside Static Small-$N$ MTEB *(P2)*
| Rank | Planned ID | Experiment | Source | Falsifiable hypothesis & Go / Kill gate |
| --- | --- | --- | --- | --- |
| **3.1** | `640` | **Entropy-Matched Multi-Temperature Attention vs. Differential Attention (`365` vs. `366`)** | I §6, IV §25, VI §37 #14 | Validate the shared-$QK^\top$ monotonicity theorem on induction-head / needle-in-a-haystack benchmarks and $4\times\text{–}16\times$ context-length extrapolation (plus RoPE/SSM decay contrast). **Go:** preserves >95% recall while matching/beating Diff-Attention perplexity. |
| **3.2** | `641`, `642` | **Ageing Multi-Scale kNN-LM (`361` + `220`)** & **Larger-Scale Multi-Temp MoE Routing (`378`)** | I §6 | **Go:** `641` beats static kNN-LM by `−0.05` to `−0.15` bits/token on drifting long-context legal/code streams with zero per-domain $\tau$ tuning; `642` preserves `−0.05` bpc MoE gains at larger scale. |
| **3.3** | `643` | **Large-$N$ Scaling ($N = 10^4\text{–}10^5$): Hybrid ANN Top-$M$ Sharp + 64-Prototype Surround + Horizon-Only Memory Compression + 1-Bit Coarse / `fp16` Sharp** | I §5, VI §37 #11, §38 #17 | **Go:** matches exact SSLR within `0.002` bits at $O(\log N)$ latency and maps the exact $N$-crossover against fine-tuning and RBF SVM; horizon-only compression beats uniform `221` (`+0.0095`). |

### Wave 4 — Reuniting with `DESIGN.md` & Production Packaging *(P2–P3)*
| Rank | Planned ID | Experiment | Source | Falsifiable hypothesis & Go / Kill gate |
| --- | --- | --- | --- | --- |
| **4.1** | `650` | **Online Switching-BMA / Block-Prequential SSLR** over `{LR, SSLR(H=100, 500, 2000, ∞)}` | I §7, IV §26 | **Go:** beats every fixed ageing horizon $H$ simultaneously on `220_stream` + regime-switch streams with zero validation split and exact prequential MDL bits. |
| **4.2** | `651` | **Tropical Free-Energy Hardening ($\Phi_k = -\tau \log p_k$) & Depth-$k$ Symbolic Predicate Bank (Levin complexity)** | IV §24, VI §38 #19 | **Go:** hardening $\tau_1 \to 0^+$ converges smoothly to finite Voronoi rules (eliminating 0.5–9.4 bit blowup); symbolic predicate bank solves *Diversity*-type rules inside BMA. |
| **4.3** | `652` | **Matryoshka SAE / Named-Concept "Explainability Tax" Pareto Curve** | I §7, II §6, VI §37 #13 | **Go:** quantifies exact bit gap between $k \in \{4, 16, 64, 256\}$ human-checked named attributes and opaque dense BGE SSLR+BMA. |
| **4.4** | `653` | **Continuous-Output Soft LUTs (Counted Gaussians: Interpolated vs. Mixture) + Tangent-Bundle Local-Linear Smoothing** | I §7, V §33 | **Go:** beats small MLPs/MDNs in bits at $n = 300\text{–}10{,}000$ on low-$d_{\text{int}}$ continuous/multimodal signals (`ContrastiveSoftmax.md §6b`) and cuts boundary bias. |
| **4.5** | `contmus` pkg | **Production `ScaleSpaceClassifier` (`sklearn` API) + Lifecycle Workflows** | II §12–13, VI §37 #10 | Packages `616` + `.explain(top_k=5)` + `.add_examples()` + `.forget()` + `.audit_labels()` + `.preview_edit()` + encoder/drift guardrails + cold-start (`2600`) + two-axis abstention + test-time LLM escalation w/ write-back + density-weighted BMA active learning (fixing `238`). |

---

## 3. Experimental Dependency Flow

```mermaid
flowchart TD
    W0["Wave 0 (Live): Track D Parity + 507/508 + Splits 1-3"]
    W1A["Wave 1A (Queued): 600 Sobolev + 605 ALO Full-Data BMA"]
    W1B["Wave 1B (Queued): 602 Active/LDA + 606/607 Scale-Dep Whitening"]
    W1C["Wave 1C (Queued): 601 Dir-PPM + 603 W-Subspace + 604 Ind-Diffusion"]
    W1D["Wave 1D (Next Quick Wins): 608 Coifman-Lafon + 609 N_eff Ladder + 610 Fisher-Rao + 611 Tweedie + 612 q-Log + 613 Hyperbolic"]
    W2A["Wave 2A: Track A Champion (615) & 80/20 Production Stack (616)"]
    W2B["Wave 2B: DS Stress Suite (Noise, Group/Time Splits, Costs, Text+Tab)"]
    W2C["Wave 2C: Dual Row-Space + Schur-Newton + Exact Laplace MDL (630)"]
    W3["Wave 3: LM-Internal contmus (365 vs 366 Recall, Ageing kNN-LM, MoE) & Large-N (640-643)"]
    W4["Wave 4: Switching-BMA, Tropical Hardening, Symbolic Predicates, SAE Tax, Soft LUTs, sklearn Pkg"]

    W0 --> W2A
    W1A --> W2A
    W1B --> W2A
    W1C --> W2A
    W1D --> W2A
    W1A --> W2C
    W2A --> W2B
    W2A --> W4
    W2B --> W4
    W0 --> W3
```

---

## 4. Six Generation Rules for All Future Experiments

Distilled from the 78+ completed trials and 6 disciplinary reviews so every new candidate clears known failure modes before code is written:

1. **No learned per-query or per-task gates on `c` at small $n$.** All 9 tested gates (`29`, `30`, `31`, `63`, `65`, `104`, `105`, `186`, `187`) lost to validation overfitting (non-renormalizable UV-divergent operators at $n \le 750$). Use **zero-parameter conjugate/geometric invariance** (`601`, `608`, `609`) or **exact $\tau = 1$ BMA** instead.
2. **No blind memory pruning on clean benchmarks.** Uniform compression/editing (`221`, `223`, `224`) destroys boundary and rare-class precedents. Restrict memory reduction to **horizon-only compression** (`643`) or **human-in-the-loop `.audit_labels()`** verified under injected label noise (`620`).
3. **Always nest `ref`/`LR` or combine via exact $\tau = 1$ BMA at $a = 0.003$.** Post-hoc validation tuning (`293`, `122`, LOO Safe-Bayes, MLE stacking) overfits; exact $\tau = 1$ BMA (`720`, `722`, `508`) eliminates selection regret and losing families at zero tuning cost (m-geodesic over competing models, e-geodesic over complementary features).
4. **Enforce strict track, constraint & edge-case hygiene.** Never mix transductive (`234`) into inductive claims; keep multi-bank net sums on the simplex ($s_b \ge 0$ when $\sum c = 1$, preventing the $+533$-bit flat-direction blowup caught in `507`); always guard `K = 1` (`SDSEyeProtection`) and unseen $n < d$ nullspace directions.
5. **Maintain dimensionless physical scaling.** Normalize covariance spectra by $\bar{\lambda} = \operatorname{tr}(\Sigma)/d$ and align kernel radii to $0.17\, d_1^{(j)}$ (or exact $N_{\text{eff}}$ entropy matching) whenever distances are transformed.
6. **Pre-register hypothesis, family-clustered SE (`cSE`), and kill criterion.** Score every idea through `proto/ideas_summary.py` against **both** `0` (SSLR ref) and `720` (full-grid BMA), reporting paired `cSE` and macro-family mean.

---

## 5. Complete Cross-Index: All 19 Scale Axes → Experiments

| Axis | Knob | Existing proof | Roadmap experiment(s) |
| --- | --- | --- | --- |
| 1. Spatial / kernel radius | $\tau$ or $N_{\text{eff}}$ | `sslr.py`, `0.17 d₁` | `600`, `609` ($N_{\text{eff}}$ ladder) |
| 2. Spectral / covariance | $\epsilon$ in $(\Sigma + \epsilon I)^{-1}$ | `278` (*Diversity* `−0.251`) | `602`, `606`, `607` ($M_{\text{safe}}(\tau)$) |
| 3. Regularization / RKHS | $\lambda = 1/(2Cn)$ | `720`, `721` | `605` (ALO), `630` (Newton + $\gamma_{\text{eff}}$) |
| 4. Compositional / linguistic | Char $\to$ tokens $\to$ doc | `95`, `270`, `508` | `616` (80/20 w/ `95`) |
| 5. Depth & width | Layer $\ell$, MRL dims $d$ | `263`, `mrl` | `616` / `643` |
| 6. Manifold / diffusion hops | Graph powers $S^m$ | `234` (WikiChem) | `604` (inductive Nyström), `614` (Ricci) |
| 7. Temporal / plasticity | Ageing half-life $H$ | `217`, `218`, `220` | `650` (Switching-BMA over $H$) |
| 8. Statistical / evidence | $N$, Dirichlet $\alpha$ | `2010`–`2073`, `a` | `601` (Dirichlet PPM), `643` (large-$N$) |
| 9. Environment / invariance | Language / domain mean | `401`–`419` (24/24) | `621` (group/time splits), `631` (antithetic) |
| 10. Test-time compute | 0.05 ms $\to$ 5 ms $\to$ 500 ms | `215`, `217`, `336` | `contmus` pkg (escalation + write-back) |
| 11. Numeric precision | 1-bit $\to$ `int8` $\to$ `fp16` | `minilm_fp16`/`int8` | `643` (1-bit coarse + `fp16` sharp) |
| 12. Diffusion / Tweedie | Noise $\sigma = \sqrt{\tau/2}$ | Kernel weights $w_i$ | `611` (Tweedie residual bank) |
| 13. $L_0$ concept sparsity | Active SAE concepts $k$ | `DESIGN.md §6b` | `652` (Matryoshka SAE explainability tax) |
| 14. Sequence frequency / SSM | RoPE $\omega_j$ / SSM decay | `365`, `378` | `640` (multi-temp attn + decay contrast) |
| 15. Wilsonian RG coupling | Running $c(\tau)$ | 9/9 gates failed | `600` (Sobolev/RG smooth `c`) |
| 16. Kaluza–Klein / antithetic | Compact modes & mirror cancel | `278`, `3100`–`3112` | `606`/`607`, `631` (antithetic banks) |
| 17. Holographic horizon area | Boundary vs. interior | `analyses.md §288`, `221` | `643` (horizon-only compression) |
| 18. Kerr frame-dragging | Skew-symmetric $x^\top \Omega y$ | *ContractNLI*, `220` | `631` (low-rank asymmetric similarity) |
| 19. Algorithmic / circuit depth | Program length + steps | *Diversity* rules | `651` (Depth-$k$ symbolic predicates + tropical hardening) |

---

## 6. Detailed Selection Dossiers for Wave 1B (`608`–`614`)

Wave 1A (`600`–`607`, already implemented in `proto/ideas_next.py`) addresses the core Part I & III bottlenecks (Sobolev convex `c`, ALO full-data BMA, Dirichlet PPM, nullspace-safe & scale-dependent whitening, OOF $W$-subspace, inductive Nyström diffusion). **Wave 1B (`608`–`614`)** selects the seven highest-ROI zero- and one-parameter constructions from Parts IV–VI. Every entry below explicitly distinguishes itself from a previously failed cousin in `idea_trials.md`:

### `608` — Coifman–Lafon $\alpha$-Anisotropic Normalization & Sinkhorn Bistochastic Bank *(Part V §28)*
- **Formulation & params:** Precompute stored kernel density $q_\tau(x_i) = \sum_{m \ne i} K_\tau(x_i, x_m)$ per level $\tau_j$, and reweight $\tilde{K}_{\tau_j}^{(\alpha)}(x, x_i) = K_{\tau_j}(x, x_i) / q_{\tau_j}(x_i)^\alpha$ for $\alpha \in \{0.5, 1.0\}$ (**0 learned parameters**, strictly inductive). Include a 5-step Sinkhorn doubly stochastic scaling variant (`608b`) on the stored kernel.
- **Why it is NOT failed `88` (CSLS hubness, `+0.0054`):** CSLS subtracted a linear mean-similarity offset in cosine space, warping local distances anisotropically. Coifman–Lafon $\alpha = 1$ cancels the exact second-order sampling-density drift $2\langle \nabla \log \rho, \nabla f \rangle$ in the Minakshisundaram–Pleijel heat expansion, recovering the intrinsic Laplace–Beltrami operator $\Delta_{\mathcal{M}}$.
- **Target families & kill gate:** Class-imbalanced and rare-class families (OPP115, CUAD, WikiChem). **Promote** if paired $\Delta \le -0.002$ or rare-class ($<10$) bits improve by $\ge -0.015$ with zero harm on balanced families; **kill** if MiniLM $\Delta > +0.003$.

### `609` — Entropy-Matched ($N_{\text{eff}}$) Universal Scale-Space Ladder *(Part IV §23)*
- **Formulation & params:** Replace the fixed geometric temperature grid `LADDER` with a 16-level target perplexity ladder $N_{\text{eff}} \in \{1.5, 2, 3, 4.5, 6.5, 10, 15, 22, 33, 50, 75, 110, 165, 250, 380, 600\}$ (capped by $n_s - 1$). For every query $x$ and level $j$, solve $H(w(x; \tau_j(x))) = \ln N_{\text{eff}, j}$ via 6 vectorized Newton steps on $\log \tau$ (**0 learned parameters**).
- **Why it is NOT failed `2`/`3`/`4`/`89` (local bandwidths, `+0.0002` to `+0.0046`):** Previous local-bandwidth ideas divided $d$ by $d_1(x)$ or $d_{10}(x)$—normalizing *density* while remaining completely blind to **local intrinsic dimension $d_{\text{int}}(x)$** (sheet-like $d_{\text{int}} \approx 3$ legal templates vs. $d_{\text{int}} \approx 18$ semantic topics). Entropy matching normalizes global scale, local density, *and* local $d_{\text{int}}(x)$ simultaneously.
- **Target families & kill gate:** Mixed-$d_{\text{int}}$ tasks, MiniLM (higher within-task IQR of $\log d_1$), and cross-domain transfer (`img`, `tab`, `pair`, `varscale`). **Promote** if paired $\Delta \le -0.003$ or if it collapses the cross-domain peak shift across `tab`/`img`/`pair` onto universal $N_{\text{eff}} \approx 5$.

### `610` — Pullback Fisher–Rao Metric Bank *(Part V §30)*
- **Formulation & params:** Fit 5-fold OOF plain LR to obtain $p_{\text{LR}}^{\text{oof}}(x_i)$ for stored points and $p_{\text{LR}}(x)$ for queries. Compute exact Fisher–Rao spherical geodesic distance $d_{\text{FR}}(p, q) = 2\arccos\big(\sum_k \sqrt{p_k q_k}\big)$ and build a hybrid bank on $d_{\text{pull}}^2(x, x_i) = (1 - \beta)d_{\text{chord}}^2(x, x_i) + \beta\, d_{\text{FR}}^2$ for $\beta \in \{0.25, 0.5, 0.75\}$ (**1 scalar parameter**, 0 metric weights).
- **Why it is NOT failed `81` (learned linear metric, `+0.1315`) and differs from `603` ($W$-subspace):** `81` learned $D \times r$ unconstrained parameters on noisy LOO. `610` learns zero metric weights and—unlike flat $W$-projection (`603`)—applies the exact nonlinear Fisher–Rao curvature $G_{\text{FR}}(x) = W^\top \operatorname{Cov}_p(Y) W$, contracting confident class interiors while stretching space orthogonally across decision boundaries.
- **Target families & kill gate:** Templated legal tasks (*Diversity*, *SCDBP*, *ContractNLI*, *CUAD*). **Promote** if it beats `0` on legal families by $\ge -0.015$ or adds anti-correlated BMA lift on top of `603` and `602`.

### `611` — Tweedie Denoising Residual Bank *(Part VI §37 #12)*
- **Formulation & params:** Using the *already-computed* kernel weights at $\tau \in \{0.17\,d_1, 0.5\,d_1\}$, compute the zero-training Tweedie manifold expectation $\hat{x}(\tau) = \sum_i w_i(x; \tau)\,x_i$ (LOO for stored points) and build a secondary reading bank on unit-normalized local deviations $r(x; \tau) = \operatorname{unit}(x - \hat{x}(\tau))$ (**0 learned parameters**).
- **Why it is NOT failed `182` (global template subtraction, `+0.0010`) or `96` (1-NN cluster residual, `+0.0106`):** `182` subtracted one global mean across the whole dataset; `96` projected onto a noisy single hard cluster. Tweedie denoising subtracts the *smooth local manifold expectation* at each query, isolating the exact non-boilerplate clause that distinguishes nearby templates.
- **Target families & kill gate:** *Diversity*, *ContractNLI*, *CUAD*. **Promote** if it beats `0` on templated legal families or earns $\ge 5\%$ average BMA weight inside portfolio BMA (`508+`).

### `612` — Tempered $q$-Logarithm ($\alpha$-Geodesic) Reading *(Part IV §22)*
- **Formulation & params:** Replace $\log p_{kj}(x)$ in `sslr.readings` with Tsallis $q$-logarithm $\ln_q(p) = (p^{1-q} - 1) / (1 - q)$ for $q \in \{0.85, 0.92, 0.97, 1.0\}$ (**1 scalar parameter**). Evaluate on clean MTEB **and** on the 5%/10%/20% label-noise stress test (`620`).
- **Why selected:** On clean MTEB ($1\%$ label noise), the pure e-geodesic ($q \to 1$) is near-optimal, so `612` is expected to be neutral there—its selection is explicitly justified by **enterprise robustness** under 10–20% mislabelled precedents, where a single poisoned cold neighbor creates an unbounded $-\infty$ log-pole under $q = 1$.
- **Kill gate:** Keep if neutral ($\le +0.001$) on clean MTEB **and** wins by $\ge -0.010$ bits at 10–20% label noise.

### `613` — Gromov $\delta$-Hyperbolicity Diagnostic + Poincaré Hyperbolic Bank ($\mathbb{H}^d_c$) *(Part V §31)*
- **Formulation & params:** First run an `A`-class diagnostic computing the 4-point Gromov $\delta$-hyperbolicity ratio on all 100 MTEB tasks (cost: seconds). Then map centered embeddings (and unnormalized `minilm_raw` where norm encodes specificity) via $\exp_0^c(v) = \tanh(\sqrt{c}\|v\|)\frac{v}{\sqrt{c}\|v\|}$ into $\mathbb{B}^d_c$ ($c \in \{0.1, 0.5, 1.0\}$) and read with exact hyperbolic distance $d_{\mathbb{H}}$ (**1 scalar curvature $c$**).
- **Target families & kill gate:** Deep tree/taxonomy families (WikiChem, ArXiv, DBpedia, Banking77, CUAD). **Promote** if gain correlates negatively with Gromov $\delta$ and beats `0` by $\ge -0.004$ on the lowest-$\delta$ quartile.

### `614` — Unsupervised 2-Step Forman–Ricci Flow Bank *(Part V §32)*
- **Formulation & params:** Build the stored $k$-NN graph ($k = 10$), compute fast combinatorial **Forman–Ricci curvature** ($O(nk^2)$, seconds per task) on stored edges, apply 2 unsupervised Ricci-flow steps $d^{(t+1)} = \operatorname{clip}(1 - \eta \kappa_F)\,d^{(t)}$, compute shortest-path / diffused distances, and extend inductively to validation/test queries via 1-hop Nyström attachment. *(Only escalate to exact 1-Wasserstein Ollivier–Ricci if Forman–Ricci shows a clear positive signal.)*
- **Why it is NOT failed `223` (Wilson editing):** Never deletes training points and never uses labels to warp the graph—purely contracts positively curved clusters and stretches negatively curved bottlenecks.
- **Kill gate:** **Promote** if it beats `0` on folded topic/legal manifolds or adds complementary lift alongside `604`.

---

## 7. Failure-Mode Coverage & Complementarity Matrix

Instead of stacking redundant tweaks that all help the same tasks, our selected experiments are balanced across **six orthogonal failure modes**:

| Failure mode / regime | Primary experiments selected | Expected correlation with `0` | What a win unlocks |
| --- | --- | --- | --- |
| **1. Templated / boilerplate legal tasks** (*Diversity*, *SCDBP*, *ContractNLI*) | `602`, `606`/`607`, `603`, `610`, `611`, `651` | Strongly negative ($r < -0.3$) | Rescues the #1 losing regime of isotropic SSLR |
| **2. Curved / hierarchical topic manifolds** (WikiChem, ArXiv, DBpedia, Banking77) | `604`, `613`, `614` | Low / positive | Captures `234`-style manifold gains strictly inductively |
| **3. Rare classes, hub drift & neighbor-poor queries** (OPP115, CUAD, 50% query tax) | `601`, `608`, `609` | Low | Eliminates the tax on 50% of queries without overfit gates |
| **4. Small-$n$ split waste & ill-conditioned `c`** (all 100 tasks) | `600`, `605`, `630`, `723` | Universal multiplier | Reclaims `−0.020` to `−0.035` bits on *every* single-encoder model |
| **5. Enterprise noise, drift, asymmetry & mixed tabular** (`220`, *ContractNLI*, prod) | `612`, `620`–`623`, `631`, `650` | Orthogonal (deployment) | Proves production safety beyond clean IID MTEB |
| **6. LM internals & $N \to 10^6$ scaling** (attention, kNN-LM, MoE, large $N$) | `640`, `641`, `642`, `643` | Standalone impact | Highest potential scientific ceiling (recall theorem + sub-ms $10^6$ scale) |

---

## 8. Explicit Deferral & Rejection List (What We Deliberately Cut)

Disciplined selection requires stating what is **out of scope** so compute is not wasted on known dead ends:

1. **Any new learned per-query or per-task gate on `c` at $n \le 750$:** 9/9 tested gates failed. Do not revisit unless $N \ge 10{,}000$ (`643`).
2. **Free-parameter metric learning (`81`-style $D \times r$ matrices):** Catastrophic `+0.1315` overfitting. Restrict geometry adaptation exclusively to 0–1 parameter spectral/pullback/curvature operators (`602`, `603`, `606`/`607`, `610`, `613`).
3. **Uniform memory pruning / Wilson editing on clean MTEB (`221`/`223`/`224`):** Permanently closed for clean small-$n$ data; memory compression is only tested as **horizon-only compression** (`643`) or **human-in-the-loop mislabel curation** under injected noise (`620`).
4. **Adding a 3rd or 4th dense transformer encoder to `505`/`508`:** Multi-encoder gains (`93`, `269`, `508`) are already established; adding more transformers inflates serving cost without teaching anything new about the core mechanism.
5. **Exact $W_1$ Ollivier–Ricci across all 200 runs up front:** Too slow ($O(n k^3)$ LP solves per task) before screening with fast combinatorial Forman–Ricci (`614`).
6. **Remaining low-priority backlog items in `queue.txt` (old ideas `24`–`283`):** Keep paused unless a specific Wave 1 result motivates reviving one; Waves 1A–1B strictly dominate them on expected bits per GPU hour.

---

## 9. Compute-Budgeted Selection Schedules

Choose the execution tier matching available cluster time:

| Budget | Exact run list | Scientific question answered |
| --- | --- | --- |
| **Tier 1 (~2 GPU hrs)** | 1. Finish MiniLM half of `507`/`508`<br>2. Run `confirm_splits.py --mode heldout` (`img`, `tab`, `pair`, `massive`, `ml_bgem3`)<br>3. Run Wave 1A core: **`600`, `605`, `606`, `607`** | Confirms `720`/`723` vs. Track D BMA baselines outside LegalBench; tests the two highest-upside Track A bets (full-data ALO `605` + scale-dependent whitening `606`/`607`). |
| **Tier 2 (~1 Day)** | 1. Finish Wave 1A (`601`, `602`, `603`, `604`)<br>2. Implement & run Wave 1B top-4: **`608`, `609`, `610`, `611`** (+ Gromov $\delta$ audit)<br>3. Build & run **Track A Champion `615`** and **80/20 Stack `616`**<br>4. Confirm `615`/`616`/`508`/`720`/`721`/`3270` on **fresh splits `1–3`** (`confirm_splits.py --mode splits`) | Establishes the definitive single-encoder and 80/20 production champions, verified free of split-0 overfitting on fresh splits and non-legal pools. |
| **Tier 3 (~1 Week)** | 1. Run `612` + **DS Stress Suite `620`–`623`** (noise, group/time splits, cost KPIs, text+tabular)<br>2. Run `613`, `614`, `630`, `631`<br>3. Launch **Wave 3 LM Flagship `640`–`642`** (Entropy-matched multi-temp attention vs. Diff-Attention, ageing kNN-LM, scaled MoE) & **`643`** (large-$N$ horizon + 1-bit/`fp16`)<br>4. Launch **Wave 4 `DESIGN.md` revival (`650`–`653`)** + `contmus` sklearn package | Delivers both a production-hardened library and 1–2 standalone flagship papers (SSLR+ALO+Geometry, and Multi-Temp Attention Recall / Length Extrapolation). |

---

## 10. Promotion & Combination Protocol (Into Champion `615` / `616`)

To prevent split-0 kitchen-sink overfitting when assembling `615` (Single-Encoder Track A Champion) and `616` (80/20 Production Stack):

1. **Individual Promotion Gate (on split 0):** A Wave 1A/1B candidate earns entry into the champion portfolio **only if** it satisfies at least one of:
   - **Broad win:** Paired $\Delta \le -0.0020$ bits vs. `0` (with positive macro-family gain and consistent sign on both BGE and MiniLM), **OR**
   - **Complementary specialist:** Improves a major family by $\ge -0.030$ bits (like `278` on *Diversity*) with negative/low correlation ($r < 0.2$) to `0` so exact $\tau = 1$ BMA gains strictly from adding it as a separate family.
2. **Operational Guard:** Strictly inductive (no `t.xt` access), passes `K = 1` and $n < d$ edge-case tests, and stays under **2 ms/query on CPU** at $n = 750$.
3. **Final Untouched Confirmation Gate:** Freeze the champion architecture (`615`, `616`, `508+`) based *solely* on split 0, then evaluate it **once, untouched** via `proto/confirm_splits.py` on **fresh MTEB splits `1–3`** and the **non-legal held-out pools** (`img`, `tab`, `pair`, `massive`, `ml_bgem3`). Only gains that survive fresh splits and non-legal pools are reported as headline improvements.
