# Further Improvement Thoughts: Six Perspectives on `contmus`

*A multi-perspective architectural and philosophical review of `contmus`—from a **Machine Learning Scientist** (Part I), a **Senior Data Scientist** (Part II), a **Linear Algebra Mathematician** (Part III), a **Creative Research Mathematician** (Part IV), a **Differential & Riemannian Geometer** (Part V), a **Cross-Disciplinary Synthesis on All Axes of Scale Beyond Whitening** (Part VI), and a **Holistic Prioritization & Experiment-Generation Guide** (Part VII, mirrored in [research/experiment_roadmap.md](research/experiment_roadmap.md)).*

---

# Part I — Machine Learning Scientist Perspective

---

## 1. Executive diagnosis: what the experiments actually discovered

Strip away the historical path ([STORY.md](STORY.md)), and the current workhorse model—Scale-Space Logistic Regression (SSLR) with full-grid Bayesian Model Averaging (`idea 720`)—is a **semi-parametric Product-of-Experts**:

$$p(y = k \mid x) \propto \underbrace{\exp(b_k + w_k^\top x)}_{\text{global parametric linear model}} \cdot \underbrace{\prod_{j=1}^{L} p_{\text{mem}}(y = k \mid x; \tau_j)^{c_j}}_{\text{zero-dual multi-scale kernel ratio}}$$

Seen through statistical learning theory, this architecture is unusually clean because its two halves have **opposite bias–variance profiles** ([research/analyses.md §386](research/analyses.md)):
- The **linear term ($W x$)** has low variance in high dimensions and captures global superpositions (multi-label NLU++, subtle boilerplate-invariant clauses in *Diversity*), but has high bias on multimodal topics and collapses toward zero on rare classes ($<10$ examples).
- The **multi-scale memory** fixes the dual weights of a kernel classifier to the *raw observed labels* ($y_{ik}$) rather than optimizing $N \times K$ dual parameters. That gives **local nonlinear bias reduction** with only 16 shared scale parameters (1.51 mbit/parameter in [research/analyses.md §292](research/analyses.md)), at the cost of a small variance increase that **full-grid BMA (`720`)** cleanly cancels out.

At the same time, the completed diagnostics expose **four deep structural tensions**—each of which points directly to a high-leverage improvement:

1. **The Concentration Paradox:** According to [research/analyses.md §288](research/analyses.md), the best **10% of test examples carry 126% (median) of SSLR's total bit savings**, while **50% of test examples pay a small tax** because they lack an informative close neighbor. Yet **all nine** per-query and per-task gates on $c$ (`29`, `30`, `31`, `63`, `65`, `104`, `105`, `186`, `187`) lost!
2. **The Hidden-Regularizer Paradox:** According to [research/idea_notes.md](research/idea_notes.md) and [research/analyses.md §34, §167](research/analyses.md), the 16 half-octave reading columns have a median condition number of **$3 \times 10^8$**, 99% of batched L-BFGS runs stopped with gradient norm $> 10^{-3}$, and fully converged lone fits (`9999`) were **+0.012 bits worse** than the under-converged batched sweep (`0`). In other words, incomplete optimization was silently acting as a spectral regularizer on $c$.
3. **The Surround–LR Redundancy:** Ablations (`3100`–`3112`) and GPT-2 kNN-LM (`361` vs. `363`) prove that the **negative surround** is massive *without* a linear head (+0.075 bits/label on 90/100 BGE tasks; −0.055 bits/token in legal kNN-LM), yet *inside* SSLR, $W x$ absorbs almost all of it (+0.0019 bits/label overall) while the residual negative surround actively hurts templated tasks (*Diversity*, where $c \ge 0$ wins by −0.123 bits on 5/5).
4. **The Philosophy Split:** The original manifesto ([DESIGN.md](DESIGN.md), [RulesToCode.md](RulesToCode.md)) aimed for **prequential MDL, small auditable rule programs, and continuous signal predictors**. The strongest current system (`505`/`720`) is a **117-model BMA ensemble / multi-bank portfolio over opaque 768-D embeddings** evaluated on static train/val/test splits where two-part MDL (`analyses.md §281`) is swamped by $d \cdot K$ linear weights.

The six directions below attack these four tensions directly rather than adding more fragile knobs.

---

## 2. Direction 1 — Solving the Concentration Paradox without overfit gates: LR-backed hierarchical Dirichlet shrinkage

### Why all 9 gates failed, and why 50% of queries still pay a tax
Every failed gate (`29`, `30`, `31`, `63`, `65`, `104`, `105`, `186`, `187`) tried to learn extra gating parameters (e.g., $16$–$32$ `level × feature` weights in `SSLRX`) from $n \le 750$ examples. On small data, those extra parameters overfit far more than they save.

Meanwhile, look at *why* queries without close neighbors pay a small tax in standard SSLR:
$$p_{kj}(x) = \frac{\sum_i e^{-d(x, x_i)/\tau_j}\, y_{ik} + a\,\pi_k}{\sum_i e^{-d(x, x_i)/\tau_j} + a}$$

There are two subtle design flaws in this formula:
1. **Unnormalized backoff $a$ acts as a wildly varying distance cutoff.** Setting $a = 0.003$ across all 16 temperatures means $e^{-d/\tau_j} = a$ at $d_{\text{cut}} = -\tau_j \ln(0.003) \approx 5.8\,\tau_j$. At $\tau = 0.01$, almost every point falls below $a$ and collapses to $\pi_k$; at $\tau = 0.16$, even mediocre neighbors at $d = 0.7$ still have $e^{-0.7/0.16} \approx 0.013 \gg a$ and dominate the backoff!
2. **Backing off to the constant class prior $\pi_k$ throws away $p_{\text{LR}}(k \mid x)$.** When a query sits in a sparse region with poor local precedent, SSLR backs off to the *uninformative marginal class prior* $\pi_k$—and then multiplies that noisy reading into the logit sum anyway! And idea `325` (post-hoc global mixture $(1-\lambda) p_{\text{LR}} + \lambda p_{\text{kNN}}$) failed (+0.0226 bits behind SSLR) because a *global* constant $\lambda$ cannot distinguish a query with 5 near-exact precedents from a query sitting in empty space.

### The parameter-free Bayesian fix: Dirichlet updating with $p_{\text{LR}}(k \mid x)$ as base measure
Instead of multiplying an $\pi$-backed memory into LR logits—or training a 16-parameter gate—use **conjugate Dirichlet updating where out-of-fold logistic regression is the prior base measure**:

$$p_{\text{post}}(k \mid x; \tau) = \frac{\sum_i \tilde{w}_i(x; \tau)\, y_{ik} + \alpha(\tau)\, p_{\text{LR}}(k \mid x)}{\sum_i \tilde{w}_i(x; \tau) + \alpha(\tau)}$$

where kernel weights are **density-normalized** by the task's typical nearest-neighbor weight, $\tilde{w}_i(x; \tau) = e^{-(d(x, x_i) - d_1)/\tau}$ (so a neighbor at the typical distance $d_1$ contributes exactly $1$ pseudo-count, and $\alpha(\tau)$ has a clean physical unit: *equivalent sample size of the linear prior*!).

- **Zero learned gate parameters:** The effective trust in memory is automatically $\lambda(x) = \frac{E(x)}{E(x) + \alpha}$, where $E(x) = \sum_i \tilde{w}_i(x; \tau)$ is the local evidence behind query $x$.
- **Eliminates the 50% tax:** When $x$ sits in a sparse or ambiguous region ($E(x) \ll \alpha$), $p_{\text{post}}$ collapses smoothly to $p_{\text{LR}}(k \mid x)$—**paying zero bits of noise** where memory has nothing to say. When $x$ lands next to 5 tight precedents ($E(x) \gg \alpha$), memory overrides LR cleanly.
- **Natural multi-scale hierarchy (continuous PPM / Pitman–Yor):** Instead of summing 16 parallel $\pi$-backed log-readings, chain the scales hierarchically from coarse to fine:
  $$p^{(L)}(k \mid x) = p_{\text{LR}}(k \mid x), \qquad p^{(j-1)}(k \mid x) = \frac{\sum_i \tilde{w}_i(x; \tau_{j-1})\, y_{ik} + \alpha_{j-1}\, p^{(j)}(k \mid x)}{\sum_i \tilde{w}_i(x; \tau_{j-1}) + \alpha_{j-1}}$$
  This is the exact continuous generalization of **Prediction by Partial Matching (PPM) / Interpolated Kneser–Ney** from [DESIGN.md §2b](DESIGN.md): every finer scale only overrides the coarser scale proportionally to its own local evidence, and the coarsest scale falls back cleanly to LR! (One can still allow an optional small signed contrast step on top for the *standalone* no-LR / kNN-LM case.)

---

## 3. Direction 2 — Decoupling regularization from accidental early stopping: smooth convex scale-space & no-split ALO

### Fixing the $3 \times 10^8$ condition number and the non-convex ring penalty
The discovery in [research/idea_notes.md](research/idea_notes.md) that lone converged fits (`9999`) are **+0.012 bits worse** than under-converged batched fits (`0`) is a critical warning: the current model relies on accidental incomplete L-BFGS convergence to damp high-frequency oscillations across the 16 collinear half-octave columns.

Now that [proto/sslr.py](proto/sslr.py) has been updated to converge cleanly (`batch_by_c=True, polish_tol=1e-4`), the **regularization on $c$ itself** should be upgraded so that the *exact* optimum is well-posed and never overfits:

1. **Treat $c(\log \tau)$ as a smooth 1-D filter (Sobolev / GP prior over $\log \tau$):**
   The 16 weights sit on an ordered physical axis ($\log \tau$). Replace the non-convex ring penalty $(\sum|c_j| - T)^2$ with a **strictly convex** quadratic penalty combining shrinkage and smoothness:
   $$\Omega(c) = \frac{R}{2}\Big(\sum_j c_j - 1\Big)^2 + \frac{\lambda_0}{2}\|c\|^2 + \frac{\lambda_2}{2}\|D_2 c\|^2$$
   where $(D_2 c)_j = c_{j+1} - 2 c_j + c_{j-1}$ is the discrete second derivative along $\log \tau$.
   - **Why this works:** It allows smooth centre–surround ("Mexican hat") shapes effortlessly, while strictly forbidding $+15 / -15$ Nyquist jitter between adjacent half-octave levels—the exact mode that caused `9999` to overfit!
   - **Bonus:** Strictly convex objective $\implies$ unique global optimum, reproducible across CPU/GPU and batch sizes, and compatible with analytical Leave-One-Out formulas below.

2. **Reclaim the lost 25% of training data via Approximate Leave-One-Out (ALO) instead of a validation split:**
   Look at the two largest Track A losses/gains in the entire benchmark:
   - Holding out 25% of training data for validation costs **−0.020 bits/label** (`132` / `1320`, #1 in Track A!).
   - Selecting from a grid on that tiny validation set ($n_{\text{val}} = 38\text{–}250$) incurs another **0.0239 bits/label** of selection regret ([research/analyses.md §152](research/analyses.md)).

   Together, **splitting off a validation quarter costs ~0.03–0.04 bits/label**—larger than SSLR's entire gain over LR!
   Because our convex SSLR objective is twice-differentiable and low-sample ($n \le 1000$), we can fit on **100% of the labelled data** and score every hyperparameter setting $(C, \lambda_0, \lambda_2)$ using **Approximate Leave-One-Out (ALO)** (the single-Newton-step / leverage-corrected LOO logit formula for regularized logistic regression, with the already-LOO reading matrix $F_{\text{loo}}$ held fixed!), and then form the **exact full-grid BMA (`720`) from all $n$ ALO log-likelihoods**!
   - **Expected impact:** Simultaneously captures `132`'s full-data gain (−0.020 bits), `720`'s BMA variance reduction (−0.011 bits), *and* 4× lower BMA weight variance (computed on $n$ points instead of $n/4$).

---

## 4. Direction 3 — Zero-overfit task-adapted geometry: why `278` won and `81` blew up

One of the sharpest lessons of the search is the contrast between two metric ideas:
- **`81` (learned linear metric):** catastrophic overfitting (`+0.1315` paired, worst idea tested).
- **`278` (shrunk unsupervised whitening $(\Sigma + \epsilon \bar{\lambda} I)^{-1/2}$):** a standout winner on BGE (`−0.0132` overall, **−0.251** on *Diversity*), and strongly anti-correlated ($r = -0.51$ to $-0.66$) with every other bank.

Why did `278` work where `81` failed? Because on templated tasks (*Diversity*, *ContractNLI*), 95% of embedding variance is **shared boilerplate**; unsupervised whitening suppresses high-variance template axes with only **1 scalar hyperparameter** ($\epsilon$).

That immediately suggests two **1-parameter closed-form supervised geometry banks** that cannot overfit like `81`:

1. **Out-of-fold $W$-Subspace Memory Bank (Zero extra metric parameters!):**
   We already fit a regularized linear head $W \in \mathbb{R}^{K \times D}$! The row space of $W$ (dimension $\le K - 1$, often 1–10 dims!) is the **exact task-relevant discriminative subspace**.
   - Compute 5-fold out-of-fold linear projections $u_i = W^{(-f)} x_i$ (or unit-normalized logits $z_{\text{LR}}^{(-f)}(x_i)$) for stored points, and $u(x) = W x$ for queries.
   - Build a 16-level reading bank on cosine distance in this **task-projected subspace** (or a 1-parameter blend $d_\beta = (1-\beta) d_{\text{cos}}(x, x_i) + \beta\, d_{\text{cos}}(u, u_i)$).
   - **Why it should crush templated tasks:** On *Diversity*, raw cosine distance is blinded by identical boilerplate; distance in the $W$-subspace measures *only* whether two cases agree on the state-diversity and amount-in-controversy coordinates!
   - **Why it won't overfit:** No new metric matrix is learned; it reuses the already L2-regularized $W$ with out-of-fold protection against self-leakage.

2. **Shrunk Within-Class (LDA) Whitening Bank (`278b`):**
   `278` whitened by the *total* covariance $\Sigma_{\text{tot}} = \Sigma_W + \Sigma_B$. Whitening by the **shrunk within-class covariance** $(\Sigma_W + \epsilon \bar{\lambda} I)^{-1/2}$ (closed form, 1 parameter $\epsilon \in \{0.1, 1.0\}$) explicitly crushes **nuisance variation within classes** (boilerplate, author style, document length) while preserving **between-class separation** $\Sigma_B$. Like `278`, it is strictly inductive and pairs naturally inside `508` (inductive portfolio BMA).

---

## 5. Direction 4 — Scaling past $N = 750$: sub-linear memory and hybrid sharp/prototype scale-space

Right now, almost all MTEB experiments live at $N \le 750$ stored examples (0.05 ms exact matrix multiply). Three concrete scientific questions open up as $N$ grows to $10^4$–$10^7$:

1. **Hybrid exact-sharp / clustered-surround scale-space:**
   Idea `221` (prototype compression) failed (`+0.0095`) because replacing raw stored points with k-means centroids destroys the **sharp** reading ($\tau \approx 0.17\,d_1$, where $N_{\text{eff}} \approx 5$ individual precedents matter!).
   Yet the intrinsic-dimension theory ([research/paper.md §3.8](research/paper.md)) proves that at $\tau_{\text{peak}}$, weights decay as $k^{-2/(\alpha d_{\text{int}})}$, so the top $M = 64\text{–}128$ nearest neighbors (retrieved in $O(\log N)$ via HNSW/IVF-PQ) carry $>99\%$ of the sharp mass—while the **warm surround levels** only need a tiny fixed table of $K_p \approx 64$ clustered prototypes!
   Combining **exact ANN top-$M$ for sharp levels + compact prototypes for broad surround** achieves $O(\log N)$ scaling *without* sacrificing sharp-precedent precision.

2. **Query-adaptive bank routing via local precision (no learned gates):**
   In `505` / `508`, full-grid BMA assigns one *task-level* posterior weight $W_b$ to each bank (dense BGE, char $n$-grams, token MaxSim, whitened). Yet on a single task, some test queries have an exact character $n$-gram or MaxSim phrase match while other queries are paraphrases where only the dense semantic encoder has close neighbors!
   Extending the **LR-backed Dirichlet update** (Direction 1) across banks—summing evidence-weighted pseudo-counts $\sum_b \gamma_b \sum_i \tilde{w}_{b,i}(x) y_{ik}$ where $\gamma_b$ is the bank's validation posterior reliability—lets whichever bank actually *found a close precedent for this specific query* automatically dominate that query's prediction.

3. **Benchmarking the large-$N$ regime ($N = 10^4$–$10^5$):**
   On $N \le 750$, every extra parameter loses because validation has $\le 250$ points. Testing whether the failed mechanisms (per-class $c$, local bandwidths, residual duals / 1-step Kernel LR, and fine-tuned encoders) cross over at $N = 10{,}000+$ will establish the true scaling law of SSLR vs. fine-tuning and RBF SVMs.

---

## 6. Direction 5 — Where contrastive multi-scale softmax shines *brightest*: inside foundation models

A striking meta-finding of the repository is that **the original contrastive multi-scale softmax (`contmus`) actually pays off *far more* inside neural language models than inside SSLR!**

Look at the numbers from [research/paper.md §5.5](research/paper.md):
- **GPT-2 kNN-LM (`361` vs. `363`):** Signed multi-scale kNN-LM beats single-scale kNN-LM by **−0.055 bits/token** on legal text and **−0.034** on WikiText, while restricting $c \ge 0$ collapses by **+0.164 bits/token**!
- **TinyLM MoE routing (`378`):** Multi-temperature MoE routing gains **−0.0506 bpc** over single-temperature routing.
- **TinyLM attention (`365` vs. `366`):** Multi-temperature attention beats baseline bpc (`1.5031` vs. `1.5121`) while **preserving associative recall (`0.9965` vs. `0.9995`)**, whereas Differential Transformer attention (`366`) collapses associative recall to **`0.1135`**!

**Why does `contmus` shine so much harder here?** Because inside an autoregressive LM (50k+ vocab) or inside a transformer layer, you **cannot** fit a task-specific residual linear classifier $W x$ on the fly—so the signed centre–surround temperature contrast is doing irreplaceable work!

Three high-impact research bets follow directly:

1. **Test-time adaptive memory for frozen LMs (`361` + `220` ageing + $\tau = 0.17\,d_1$):**
   Combine signed multi-scale kNN-LM with an **ageing sliding cache** (`220`) over long documents, repositories, or user sessions—using the $2/d_{\text{int}}$ rule to set the temperature ladder automatically with zero per-domain tuning. That gives any frozen LM fast, editable, unlearnable test-time adaptation without touching weights.
2. **Investigate and publish the "Multi-Temperature Attention vs. Differential Attention" recall discovery (`365` vs. `366`):**
   Why did Differential Transformer (`softmax(Q_1 K_1^\top) - \lambda \text{softmax}(Q_2 K_2^\top)`) destroy associative recall (`0.1135`) while signed multi-temperature attention over *shared* $Q K^\top$ (`\sum c_j \text{softmax}(s_j Q K^\top)`) kept recall at `0.9965`?
   *Hypothesis:* Sharing $Q K^\top$ guarantees that the argmax key (the exact induction-head match!) always receives *strictly higher* weight at the cold scale ($s_1 > s_2$) than at the warm scale, so the contrastive difference **amplifies** the induction peak instead of allowing two independent projections $(Q_1, K_1)$ and $(Q_2, K_2)$ to accidentally cancel it! Validating this mechanism on induction-head / needle-in-a-haystack benchmarks at 100M–1B scale could be a major standalone contribution.
3. **Multi-temperature MoE routing (`378`) at larger scale:**
   Reading the exact same router logits at 2–3 temperatures with signed weights costs virtually zero FLOPs and gained −0.051 bpc on TinyLM. Test whether it improves expert specialization, reduces router collapse, and scales to larger sparse MoE transformers.

---

## 7. Direction 6 — Reuniting with the soul of `DESIGN.md`: true prequential MDL, named concepts, and continuous signals

Right now, `contmus` has two partially estranged halves:
- The **compression / formalizer / auditable-rules philosophy** ([DESIGN.md](DESIGN.md), [RulesToCode.md](RulesToCode.md)), which remains largely unbuilt.
- The **SSLR + BMA text classifier** ([research/paper.md](research/paper.md)), which works well empirically but relies on opaque 768-D embeddings and static train/val/test splits.

Three concrete moves would reunite them into a coherent scientific program:

1. **Replace static splits + naive two-part MDL with exact *Prequential* SSLR-BMA:**
   In [research/analyses.md §281](research/analyses.md), naive two-part MDL (`½ log₂ n` per weight) gave `23.7` bits/label because it brutally over-charges $d \cdot K$ L2-regularized weights. In [DESIGN.md §1](DESIGN.md), the right objective was already stated: **prequential (online) code length**,
   $$L_{\text{preq}}(M) = \sum_{t=1}^{N} -\log_2 p_M(y_t \mid x_t, \mathcal{D}_{<t})$$
   With block-prequential updates (e.g., doubling blocks $t = 16, 32, 64, 128, \dots$) and **exact sequential BMA** updating posterior weights over the model grid after every block:
   - **No validation split is wasted**, no leakage is possible by construction, and overfitting is paid for automatically in early blocks.
   - Continual learning (`217`), streaming drift (`220`), full-data refitting (`132`), and BMA (`720`) all collapse into **one single algorithm**.
   - Every architectural addition (extra bank, extra level, second encoder) earns an honest, exact **prequential bit budget**.

2. **Measure the "Explainability Tax" in bits using Sparse Named Concepts:**
   To recover the common-person explainability lost in moving to dense BGE/MiniLM ([STORY.md §6](STORY.md)), place a **Sparse Autoencoder (SAE)** or **LLM-proposed named concept bottleneck** (e.g., 50–200 human-readable binary/scalar attributes checked for faithfulness per [RulesToCode.md §4b](RulesToCode.md)) at the perception boundary. Run SSLR+BMA (and soft/hardened trees) on those named concepts and measure the exact **bit gap** against dense BGE SSLR+BMA. That turns explainability into a quantitative **bits-vs-interpretability Pareto front**—and shows exactly where human-readable rules already match black-box embeddings.

3. **Build the continuous-signal / soft-LUT benchmark ([ContrastiveSoftmax.md §6b](ContrastiveSoftmax.md), [LUTNetworks.md](LUTNetworks.md)):**
   On low-dimensional continuous signals ($d_{\text{int}} = 2\text{–}6$: sensor calibration, color LUTs, time-series residuals, codec prediction), the original key–value table with **counted Gaussian sufficient statistics** $(N_i, S_i, Q_i)$—choosing by bits between *interpolated mean* and *multimodal Gaussian mixture*—remains completely untested. That is the exact regime where `contmus` can be simultaneously **state-of-the-art in bits, data-efficient, and genuinely human-reviewable**.

---

## 8. Prioritized next experiments (pre-registerable hypotheses)

Keeping with this project's pre-registration discipline, here are the highest-leverage next experiments ranked by **expected scientific payoff per unit effort**:

| Priority | Experiment | Target tension | Falsifiable hypothesis | Expected impact |
| --- | --- | --- | --- | --- |
| **1** | **Run core Track D baselines + BMA parity** (`3250`, `327`/`3270`, `332`/`3320`, `338`/`3380`, `340`/`3400`, `321`/`3211`, `721`) + fresh splits `1–3` (`confirm_splits.py`) | Benchmark rigor | SSLR+BMA (`720`) beats every single-encoder baseline (including RBF SVM-BMA and MLP-BMA) on paired family-clustered bits across splits `1–3` and non-legal pools. | Establishes publication-grade external validity |
| **2** | **LR-backed hierarchical Dirichlet backoff** (Direction 1, density-normalized $\tilde{w}_i$, base measure $p_{\text{LR}}$) | Concentration paradox (50% query tax) | Eliminates the small loss on neighbor-poor queries without any learned gate parameters, beating both `325` and `0` on non-topic families (*Diversity*, *SCDBP*, *ContractNLI*). | **−0.005 to −0.015** bits vs. `0` (especially on legal families) |
| **3** | **Convex Sobolev-smooth `c` + ALO full-data BMA** (Direction 2: $\|D_2 c\|^2$ + L2, fitted on 100% data via ALO) | Hidden early-stopping bug (`9999`) + 25% split waste | Converges to $10^{-9}$ with zero `9999` overfitting gap, and reclaims both `132`'s full-data gain and `720`'s BMA gain in one unified fit. | **−0.025 to −0.035** bits vs. `0` (single encoder, strictly inductive) |
| **4** | **Out-of-fold $W$-subspace & shrunk-LDA whitening banks** (Direction 3) | Templated tasks & boilerplate blindness | Beats `278` on *Diversity*, *ContractNLI*, and *SCDBP* with zero extra metric parameters, adding a new anti-correlated bank to `508`. | **−0.005 to −0.015** bits on BGE (large legal wins) |
| **5** | **Multi-temperature attention vs. Differential Attention on recall & scaling** (`365` vs. `366`, Direction 5) | Why `366` collapses recall (`0.11`) while `365` keeps `0.997` | Shared-$QK^\top$ signed multi-temperature attention dominates Diff-Attention on induction-head / needle-in-haystack tasks across scales while matching or beating perplexity. | High-impact standalone LM architecture result |
| **6** | **Signed multi-scale kNN-LM + ageing cache** (`361` + `220`) | Test-time LM adaptation | Beats standard kNN-LM and static cache on long-document / streaming legal & code corpora using zero-tuned $\tau = 0.17\,d_1$. | **−0.05 to −0.15** bits/token on drifting long contexts |
| **7** | **Block-prequential SSLR-BMA + Named-Concept "Explainability Tax"** (Direction 6) | Reconciling `DESIGN.md` with SSLR | Produces an exact online MDL bit curve (no val split) and quantifies the bits-vs-interpretability trade-off between named concepts and dense BGE. | Restores the core formalizer/explainability mission |
| **8** | **Continuous-output soft LUTs (counted Gaussians: interpolated vs. mixture)** (`ContrastiveSoftmax.md §6b`) | Untested continuous-signal domain | Beats small MLPs and MDNs in bits at $n = 300\text{–}10{,}000$ on low-$d_{\text{int}}$ continuous/multimodal signals while producing an interpretable smoothness map. | Opens the non-classification half of `DESIGN.md` |

---

# Part II — Senior Data Scientist Perspective

*While Part I asks "how do we lower bits and tighten the theory?", a senior data scientist who owns production SLAs, messy labeling pipelines, shifting business taxonomies, and stakeholder trust asks a different question: **where does this architecture actually win on Monday morning, and where will real-world data break it?***

---

## 9. The undersold Day-2 production superpowers of `contmus`

On a benchmark leaderboard, `−0.035 bits/label` over logistic regression looks like a tidy academic improvement. In a real production system, however, **`contmus`'s biggest advantages aren't the 0.035 bits—they are its Day-2 operational properties**, which are currently buried in single bullets of [research/paper.md](research/paper.md):

1. **Free piggyback on existing RAG / search embeddings:**
   Most production AI stacks *already* compute and cache BGE, E5, or MiniLM embeddings for semantic search or RAG. SSLR adds **~0.05 ms on CPU** on top of vectors you are already paying to compute—requiring zero GPU serving, zero extra fine-tuned model weights per tenant, and trivially supporting hundreds of per-customer classifiers on one shared embedding service.
2. **Instant hot-patching without a retrain/QA cycle (`idea 217`):**
   When a new product launches or a billing bug causes a spike of misrouted tickets, fine-tuning a transformer (or even rebuilding a multi-stage GBDT pipeline) takes hours and risks global regressions. Dropping 10 freshly labelled examples into SSLR's memory captures **52% (median) of a full retrain's gain immediately**, with bounded local impact.
3. **Compliance-friendly unlearning (`idea 218`):**
   Under GDPR/CCPA deletion requests, removing a customer's records from a fine-tuned neural network is notoriously expensive. In SSLR, deleting those rows from the stored memory removes their local influence instantly at **0.003 bits test cost** (beating full retraining's 0.533 bits!). *(Caveat: if strict legal deletion also requires erasing their contribution from $W$, a lightweight periodic linear refit—taking milliseconds on CPU—handles $W$ while memory deletion handles instant per-case recall.)*
4. **First-class temporal ageing (`idea 220`):**
   Real business streams drift continuously (seasonality, policy changes, new slang). The streaming experiment (`220`) showed unaged memory collapsing to `1.207` bits under drift while an ageing window (`H = 500`) hit `0.620` bits—**beating LR (`0.678`) by −0.058 bits**. In production, exponential time-decay on stored examples is often worth more than any kernel tweak.
5. **Actionable review-queue explanations:**
   Even though dense embeddings aren't human-readable rules ([STORY.md §6](STORY.md)), an operations analyst reviewing a flagged ticket doesn't want a 768-D weight vector—they want **"show me the 5 past tickets that look most like this one, how they were resolved, and how confident the model is."** Because $\tau_{\text{peak}} \approx 0.17\,d_1$ naturally uses $N_{\text{eff}} \approx 5$ precedents and tightens conformal prediction sets ([research/analyses.md §256](research/analyses.md)), SSLR produces a genuinely useful human-in-the-loop audit view out of the box.

---

## 10. Real-world data hazards that the MTEB benchmark hides

A senior data scientist immediately spots four ways real production datasets differ dangerously from the 100-task MTEB harness:

### 1. Label noise & "poisoning the filing cabinet"
MTEB is unusually clean: [research/analyses.md §45](research/analyses.md) estimates only **~1% label noise** across the benchmark. Enterprise datasets routinely have **5%–15% mislabelled, stale, or annotator-inconsistent records**.
- **Why `223` (Wilson editing) and `224` (example weights) failed on MTEB—and why that could flip in production:** On clean MTEB, hard-to-classify examples are genuine boundary cases and rare sub-topics, so deleting them hurts. On noisy enterprise data, a single mislabelled example sitting at cold temperature ($\tau = 0.01\text{–}0.05$) acts as a **local landmine** that misclassifies every similar incoming query!
- **What to build instead of blind auto-pruning:**
  1. Run a **controlled label-noise stress test** (5%, 10%, 20% random *and* annotator-systematic label flips) to measure SSLR+BMA's degradation curve against LR and check whether the cold negative weight or backoff `a` absorbs noise automatically.
  2. Turn LOO surprise ($-\log_2 p_{\text{loo}}(y_i \mid x_i)$) and sharp-vs-warm disagreement into a **Cleanlab-style "Precedent Hygiene" audit** that ranks the top 2% most suspicious stored examples for **human relabelling** rather than silently dropping them.

### 2. The IID split-pooling illusion (entity, document, and time leakage)
[proto/mteb_sweep.py](proto/mteb_sweep.py) pools original train and test splits and shuffles them uniformly IID. In real production workloads—legal contracts (CUAD, ContractNLI), customer support threads, medical notes—splits are **grouped by contract/customer/account** and **ordered by time**.
- Random shuffling risks placing two clauses from the *same* contract or two tickets from the *same* customer into both memory and test. Nearest-neighbor memory looks artificially strong under entity leakage and drops sharply when evaluated on unseen contracts or future months.
- **DS fix:** Add **group-aware (contract/document/author) and chronological split evaluations** alongside IID resplits so reported gains reflect true out-of-entity, out-of-time deployment.

### 3. Bits/label vs. business KPIs, asymmetric costs, and slice regressions
Optimizing average bits/label is great for training a well-calibrated model, **but stakeholders judge models on asymmetric cost matrices, precision@recall operating points, and slice SLAs**:
- In [research/analyses.md §296](research/analyses.md), SSLR improved bits while **hurting accuracy on 22 of 200 runs**.
- In [research/analyses.md §288](research/analyses.md), **50% of individual examples got slightly worse** while 10% carried 126% of the gain.
- **DS fix:** Add a **decision-layer evaluation report** alongside bits/label: expected cost under skewed cost matrices (1:5, 1:20, 1:50 false-negative penalties), PR-AUC / recall@fixed-precision for rare classes, and **worst-decile slice regression checks** (especially across class frequency buckets and document length buckets).

### 4. Text-length truncation & mixed-modality tabular+text reality
Most enterprise classification problems are **not pure text**—a support ticket has text *plus* structured metadata (plan tier, account age, country, channel, previous contact count), and legal/financial documents routinely exceed MiniLM's 256-token / BGE's 512-token limit ([research/analyses.md §193](research/analyses.md)).
- Right now, tabular (`tab`) and text (`mteb`) are benchmarked separately. In production, the killer use case for SSLR's multi-bank architecture is **hybrid tabular + text banks**: a dense text embedding bank + a scaled/encoded structured-metadata bank + LR over both—directly competing with LightGBM-over-PCA-embeddings without needing deep multimodal fine-tuning.

---

## 11. The 80/20 production stack vs. research-leaderboard bloat

Looking at the latest multi-bank combinations (`505`, `506`) with a production engineer's eye:
- **What NOT to ship as a default:** Stacking **two separate transformers** (BGE + MiniLM) + **32-vector ColBERT token caches** (`270`, massive RAM/disk footprint) + **transductive label spreading** (`234`, impossible for real-time single-query serving!) + **117-model BMA** creates an operational maintenance trap (pinning two encoders, re-indexing token tensors on every model refresh, batch-only serving).
- **The 80/20 Production Sweet Spot:**
  1. **Single frozen encoder** you already run for search/RAG (zero extra encoding cost).
  2. **Half-grid `a = 0.003` exact BMA (`722`)** — cuts fitting cost 2× (48 SSLR + 21 LR models) while keeping essentially 100% of `720`'s gain (`−0.0341` vs. `−0.0350` bits against LR) and zero losing task families.
  3. **Optional zero-GPU lexical bank (`95` char 3–5-grams)** — huge leverage on SKUs, error codes, legal citations, and domain jargon with near-zero serving cost.
  4. **Optional 1-matrix shrunk whitening (`278`)** — automatically activated by BMA only when a domain is boilerplate/templated.
  5. **Exponential ageing (`220`)** — whenever data arrives over time.

This 80/20 stack is **strictly inductive (real-time single-query)**, fits in a few megabytes of RAM, requires no GPU at inference, and captures the vast majority of the benchmark gains with a fraction of the engineering risk.

---

## 12. Production lifecycle workflows: cold-start, open-set escalation, and fixing active learning

1. **Seamless zero-shot $\to$ few-shot $\to$ scale lifecycle (`2600` + SSLR + `722`):**
   Business taxonomies churn constantly—new intents appear every quarter with 0 to 5 labelled examples. Idea `2600` (`zero_shot_start`) proved that embedding informative class names as weighted pseudo-examples wins cleanly at 8/class (**−0.045 bits** on 26/34 tasks; **−0.20+ bits** on topic tasks). A unified production workflow lets a PM launch a brand-new class on Day 1 from **its name + 1-sentence description** (weight $w = 5$), seamlessly add real human-labelled precedents as tickets arrive (decaying the synthetic description weight as real counts grow), and transition automatically to full SSLR+BMA—**one model lifecycle from 0 labels to 100,000 labels**.

2. **First-class "Abstain / Escalate to Human" routing (`215` + conformal sets):**
   In production automation (routing, moderation, triage), the most profitable decision is often **"don't guess—route to a human."** Idea `215` already showed that SSLR's `ref_maxprob` and local kernel `density` beat `lr_maxprob` for open-set detection (`1.297` vs. `1.416`), and conformal 90% sets are tighter (`1.311` vs. `1.336`). Exposing **two distinct uncertainty signals**—(a) *epistemic / OOD novelty* (low local kernel mass $\sum w_i$, meaning "we've never seen anything like this") and (b) *aleatoric ambiguity* (high mass split across 2+ classes, meaning "similar past cases were split 50/50")—lets teams route novel anomalies to data scientists/taxonomy owners and borderline cases to human reviewers.

3. **Fixing active learning for calibrated probabilities (`idea 238`):**
   A fascinating negative result in [research/synthesis_2026-12-15.md](research/synthesis_2026-12-15.md) is that **random sampling (`0.6903` bits) beat both `lr_margin` (`0.7237`) and `reading_entropy` (`0.7309`)** in active learning (`238`).
   - *Data-scientist diagnosis:* Pure uncertainty sampling deliberately over-samples ambiguous boundary points and outliers, which **skews the stored memory's empirical distribution away from $p(x)$**—degrading probability calibration and starving unexplored regions of the manifold!
   - *The fix:* Use **density-weighted BMA disagreement** (queries where the 117 BMA models—or LR vs. memory—disagree strongly *and* local unlabeled density is high, i.e., **informative + representative** acquisition), combined with **importance-weighted memory counts** (down-weighting actively queried boundary points by their sampling propensity) so active learning improves *both* accuracy and calibrated bits!

---

## 13. Productizing `contmus` for Monday-morning adoption

Today `proto/` is a research harness (`ideas.py`, `sslr.py`, shell lock queues). Turning `contmus` into a tool a senior data scientist would actually install alongside `scikit-learn` requires four lightweight engineering primitives:

1. **Drop-in `scikit-learn`-compatible estimator API (`contmus.ScaleSpaceClassifier`):**
   - `.fit(X, y)` / `.predict_proba(X)` with built-in `722` half-grid BMA, optional `char_ngrams` and `whitening` banks, and single-file `.save()` / `.load()` serialization.
   - `.explain(x, top_k=5)` returning a structured JSON card: final class probabilities, **LR vs. memory logit breakdown**, **epistemic novelty score** ($d_1(x) / \text{median } d_1$), and the **top-5 stored precedents** (with IDs, original text/metadata, label, and softmax weight share).
   - `.add_examples(X_new, y_new, timestamps=...)` and `.forget(example_ids)` for instant hot-patching and GDPR deletion.
   - `.audit_labels()` returning training rows sorted by LOO surprise for human data-cleaning sprints.
2. **Encoder-pinning & silent-drift guardrails:**
   Store the encoder model ID, SHA/version, embedding dimensionality, and training $d_1$ quantiles inside the serialized artifact. At inference time, monitor rolling $d_1(x) / d_{1,\text{train}}$: if someone accidentally swaps `bge-base-en-v1.5` for `v1.0` or forgets L2 normalization—or if real customer traffic shifts into a new topic—the distance ratio triggers an immediate alert instead of silently degrading accuracy.
3. **"Blast Radius Preview" for precedent edits ([RulesToCode.md §4b](RulesToCode.md)):**
   Before deploying an edit that adds 20 hot-patch precedents or removes 15 mislabelled rows, run `.preview_edit(add=..., remove=..., golden_X=..., golden_y=...)` to print the exact diff on a golden evaluation suite: *how many golden predictions flip, net change in bits/cost, and which specific cases moved*. That turns live memory updates into safe, code-reviewable pull requests.
4. **Structured + text multimodal support:**
   Provide a clean `banks=[DenseBank(...), CharNgramBank(...), TabularBank(...)]` composition interface so data scientists can combine text embeddings with structured business features in 10 lines of code.

---

## 14. Senior Data Scientist priority matrix

| Priority | Initiative | Real-world problem solved | Effort | Expected practical payoff |
| --- | --- | --- | --- | --- |
| **1** | **Package the 80/20 production estimator** (`sklearn` API + `722` BMA + `.explain()` + `.add_examples()` + `.forget()` + encoder/drift guardrails) | Bridges `proto/` research scripts to a usable library teams can actually deploy on existing RAG embeddings | Medium | Unlocks real adoption & Day-2 operational leverage |
| **2** | **Label-noise stress test (5–20% flips) + `.audit_labels()` hygiene tool** | Real enterprise labels are noisy; tests whether cold precedents poison predictions and turns LOO surprise into Cleanlab-style curation | Low | Prevents silent production failures & improves dataset quality |
| **3** | **Group/entity & chronological split evaluation + business-KPI report** (asymmetric costs, PR-AUC, worst-slice checks) | Exposes IID split-pooling optimism and catches accuracy/slice regressions hidden by mean bits | Low–Med | Builds honest stakeholder confidence before rollout |
| **4** | **Hybrid text + structured-metadata multi-bank benchmark** | Real tickets/claims combine text with tabular metadata; tests SSLR+BMA vs. LightGBM + embeddings | Medium | Targets the #1 applied enterprise classification setup |
| **5** | **Cold-start taxonomy workflow (`2600` label names + descriptions $\to$ few-shot $\to$ ageing `220`)** | Handles quarterly taxonomy churn without waiting months for training data | Low | High product velocity for new intents/categories |
| **6** | **Two-axis abstention routing (novelty vs. ambiguity) + blast-radius preview** | Safe automation with human-in-the-loop review and zero-surprise precedent hot-patching | Low–Med | Directly lowers operational error cost and QA risk |
| **7** | **Density-weighted / BMA-disagreement active learning** (fixing `238`) | Makes human labelling budgets improve calibrated bits as well as accuracy | Medium | Cuts enterprise annotation cost without breaking calibration |

---

# Part III — Linear Algebra Mathematician Perspective

*Strip away the domain labels (Banking77, MTEB, LegalBench) and look purely at the matrices, operators, spectra, and conditioning inside [proto/sslr.py](proto/sslr.py), [proto/ideas_e2.py](proto/ideas_e2.py), and [proto/ideas_s4.py](proto/ideas_s4.py). Several of the project's most surprising empirical results turn out to be direct theorems of numerical linear algebra—and point to cleaner, faster, and better-conditioned formulations.*

---

## 15. Gram matrices, Hadamard powers, and why $W x$ algebraically absorbs the broad surround

Let $X \in \mathbb{R}^{n \times d}$ hold the unit-norm stored embeddings ($\|x_i\|_2 = 1$), with pairwise cosine Gram matrix $G = X X^\top \succeq 0$ ($\operatorname{rank}(G) \le \min(n, d)$, $G_{ii} = 1$) and squared distance matrix $D = 2(\mathbf{1}\mathbf{1}^\top - G)$.

At temperature $\tau_j$, the kernel matrix is an **entrywise (Hadamard) exponential** of $G$:

$$K_j = \exp^{\circ}\!\left(-\frac{D}{\tau_j}\right) = e^{-2/\tau_j}\,\exp^{\circ}\!\left(\frac{2}{\tau_j} G\right) = e^{-2/\tau_j}\sum_{m=0}^{\infty} \frac{(2/\tau_j)^m}{m!}\, G^{\circ m}$$

Three immediate algebraic consequences illuminate the empirical ablations:

1. **Positive definiteness & geometric ladder structure:** By the **Schur Product Theorem**, since $G \succeq 0$, every Hadamard power $G^{\circ m} \succeq 0$, so $K_j \succeq 0$ (strictly positive definite whenever stored rows are distinct). Moreover, on the half-octave ladder $\tau_j = \tau_0 (\sqrt{2})^j$, coarser kernels are exact entrywise fractional powers of finer ones: $K_{j+2} = K_j^{\circ 1/2}$.
2. **Exact algebraic explanation of the Surround–LR ablation (`3100`–`3112`):** By the Representer Theorem for L2-regularized logistic regression, the optimal weight matrix lies strictly in the row space of $X$, $W^* = X^\top A$ ($A \in \mathbb{R}^{n \times K}$), so LR scores queries via $b + A^\top g(x)$—purely the **degree-0 and degree-1 terms** ($\mathbf{1}\mathbf{1}^\top$ and $G^{\circ 1}$). Now expand $K_j$ at a wide temperature ($\tau_j \gg 1$):
   $$K_j = e^{-2/\tau_j}\left(\mathbf{1}\mathbf{1}^\top + \frac{2}{\tau_j} G + O(\tau_j^{-2})\right)$$
   Every wide-temperature kernel collapses onto $\operatorname{span}\{\mathbf{1}\mathbf{1}^\top, G\}$—**the exact linear subspace already spanned by $(b, W x)$**! Higher-order nonlinear terms $G^{\circ m}$ ($m \ge 2$) vanish as $O(\tau_j^{-m})$. That explains in two lines why the broad negative surround saves **+0.075 bits/label** when $W = 0$ (`3110` vs. `3100`) and becomes almost redundant (**+0.0019 bits**) once $W x$ is present.
3. **What the sharp levels contribute algebraically:** At $\tau \approx 0.17\,d_1$, the factor $2/\tau$ is large ($\sim 15\text{–}40$), activating high-degree Hadamard powers $G^{\circ m}$ whose rank grows up to the full sample size $n$ even when $n > d$. The memory bank is therefore a **zero-parameter-dual high-degree polynomial/RBF expansion** orthogonal to the low-rank linear subspace of $W x$.

---

## 16. The $\kappa \approx 10^8\text{–}10^{14}$ ill-conditioning is real Laplace-transform inversion

In [research/analyses.md §34](research/analyses.md), the 16-column reading block has a median condition number of **$2.97 \times 10^8$** and a 90th percentile of **$8.46 \times 10^{13}$** (within two orders of magnitude of `float64` machine precision!). A mathematician immediately recognizes *why*:

Writing inverse temperature $s = 1/\tau$, each unnormalized kernel sum is literally the **real Laplace transform** of the empirical class-conditional radial distance density $\rho_k(u \mid x) = \sum_i y_{ik}\,\delta(u - d(x, x_i))$:

$$\mathcal{L}[\rho_k(\cdot \mid x)](s) = \int_0^\infty e^{-s u}\, \rho_k(u \mid x)\, du$$

1. **Why signed weights (`+` peak, `−` surround) arise naturally:** Recovering the local density near $u = 0^+$ from its Laplace transform is the **Post–Widder inversion formula**, which takes alternating-sign derivatives (finite differences) with respect to $s$. Contrastive centre–surround weights are a regularized discrete inverse Laplace filter.
2. **Why $\kappa \sim 10^{14}$ is mathematically inevitable:** The real Laplace transform is a classic **severely ill-posed compact operator** whose singular values decay exponentially ($\sigma_r \sim e^{-\pi r / 2}$). Sampling it at 16 half-octave nodes guarantees that the trailing 10–12 singular directions are pure numerical noise.
3. **This single fact explains four empirical phenomena simultaneously:**
   - Why resampling $c$ shows 38% individual-weight instability ([analyses.md §37](research/analyses.md)) while the smoothed profile is stable.
   - Why 2–4 NMF atoms reconstruct 81%–89% of all fitted $c$-vectors ([mteb_report.md](research/mteb_report.md)): the **numerical rank** of the 16-level operator above noise is only $r_{\text{eff}} \approx 3\text{–}5$.
   - Why 99% of batched L-BFGS runs stalled at `grad_norm ~ 1e-2` ([analyses.md §167](research/analyses.md)): the Hessian condition number scales as $\kappa(F)^2 \sim 10^{16}$.
   - Why fully converged lone fits (`9999`) overfit by `+0.012` bits: classic **Tikhonov semi-convergence**—iterating further amplifies noise along $\sigma_{10} \dots \sigma_{16}$!

### Exact numerical linear algebra fixes

1. **Eliminate the stiff `SUM_RATIO = 100` penalty via exact hyperplane parameterization:**
   Right now, `sslr.py` enforces $\mathbf{1}^\top c = 1$ using a stiff penalty $100(\mathbf{1}^\top c - 1)^2$, needlessly multiplying the Hessian condition number by another $100\times$. Instead, let $Q \in \mathbb{R}^{L \times (L-1)}$ be an **orthonormal basis of $\mathbf{1}^\perp$** (a deterministic Helmert or Householder matrix, $\mathbf{1}^\top Q = 0$, $Q^\top Q = I_{L-1}$), and write:
   $$c(\theta) = \frac{1}{L}\mathbf{1} + Q \theta, \qquad \theta \in \mathbb{R}^{L-1}$$
   The constraint $\sum_j c_j = 1$ now holds **to machine precision ($10^{-16}$) identically**, with zero penalty stiffness!
2. **Class-centered SVD / QR preconditioning of the scale basis:**
   Because output softmax over classes $k = 1 \dots K$ is invariant to adding any constant across $k$, project the training reading tensor $\mathcal{F}_s \in \mathbb{R}^{n \times K \times L}$ onto the zero-mean class subspace $\tilde{\mathcal{F}}_s = \mathcal{F}_s (I_K - \frac{1}{K}\mathbf{1}_K\mathbf{1}_K^\top)$, form the tiny $L \times L$ Gram matrix $M = \sum_{i,k} \tilde{f}_{ik}\tilde{f}_{ik}^\top$, and take its eigendecomposition $M = V \Sigma^2 V^\top$.
   - Parametrizing $c$ in the **leading $r \in \{4, 5, 6\}$ well-conditioned eigenmodes** (or preconditioning by $(\Sigma^2 + \lambda I)^{-1/2}$) reduces $\kappa$ from **$10^{14}$ to $O(1)$**, makes L-BFGS converge in ~20 steps, and mathematically prevents semi-convergence overfitting!
   - Alternatively, express $\theta$ in a **4–5-term discrete orthogonal polynomial (Legendre/Chebyshev) basis over $\log \tau$**, which is task-independent, well-conditioned, and naturally smooth.

---

## 17. Spectral analysis of `278` (shrunk whitening): the $n < d$ nullspace amplification trap

Look closely at [proto/ideas_e2.py](proto/ideas_e2.py) (`278`):
$$W_\epsilon = (\Sigma + \epsilon \bar{\lambda} I)^{-1/2}, \qquad \hat{x} = \frac{(x - \mu) W_\epsilon}{\|(x - \mu) W_\epsilon\|_2}$$

From a matrix-analysis standpoint, `278` works brilliantly on templated legal tasks (*Diversity* −0.251) because it flattens the dominant boilerplate eigenvalues of $\Sigma = V \Lambda V^\top$. **However, when $n < d$ (true for every BGE task with $n < 768$!), `278` has a subtle spectral flaw:**

- Since $\operatorname{rank}(\Sigma) \le n - 1 < 768$, at least $768 - n + 1$ eigenvalues of $\Sigma$ are **exact zero** ($\lambda_i = 0$).
- For every stored training vector $x_s - \mu$, its projection onto $\ker(\Sigma)$ is identically **zero**.
- For an unseen **test vector** $x_t - \mu$, its component $x_\perp$ in $\ker(\Sigma)$ is **non-zero**—and $W_\epsilon$ scales $x_\perp$ by $(\epsilon \bar{\lambda})^{-1/2}$, the **largest gain of the entire operator**! Because $\hat{x}_t$ is then re-normalized to unit length, unseen nullspace directions get maximally amplified and shrink the cosine similarity of $x_t$ to every stored point!

### Three exact matrix-theoretic improvements over `278`

1. **Active-subspace spectral power filter (no nullspace blowup):**
   Compute the thin SVD of the centered stored matrix $X_s - \mathbf{1}\mu^\top = U S V^\top$ ($r = \min(n - 1, d)$, costing $O(n^2 d)$ instead of $O(d^3)$ eigendecomposition!). Define the matrix function **only on the active span** with controlled nullspace weight $\eta \in [0, 1]$:
   $$W_{\epsilon,\gamma,\eta} = V \operatorname{diag}\!\left((\lambda_i + \epsilon \bar{\lambda})^{-\gamma}\right) V^\top + \eta\,(\bar{\lambda})^{-\gamma}(I_d - V V^\top)$$
   Setting $\gamma \in \{0.25, 0.5\}$ gives fractional whitening (softer than full inverse square root) while keeping $\eta \le 1$ so unseen nullspace directions are *never* amplified above the average training eigenvalue!
2. **Generalized eigenproblem / within-class whitening ($\Sigma_W$ vs. $\Sigma_{\text{tot}}$):**
   `278` is strongly anti-correlated with other banks ($r = -0.51$ to $-0.66$) because flattening $\Sigma_{\text{tot}} = \Sigma_W + \Sigma_B$ flattens *good* topic eigenvalues (large $\Sigma_B$) along with *bad* boilerplate eigenvalues (large $\Sigma_W$). Solving the regularized **within-class** whitening operator $(\Sigma_W + \epsilon \bar{\lambda} I)^{-1/2}$ (or the regularized Fisher pencil $\Sigma_B v = \mu(\Sigma_W + \epsilon \bar{\lambda} I)v$) selectively crushes nuisance variance *within* classes while leaving between-class topic structure intact.
3. **Dual-space $O(n^2 d)$ LR & whitening when $n < d$:**
   Whenever $n < d$ (e.g., concatenated BGE+MiniLM $d = 1152$ on $n = 150\text{–}750$), projecting $X$ onto its orthonormal row-space basis $V \in \mathbb{R}^{d \times r}$ ($X = \tilde{X} V^\top$) leaves L2-regularized logistic regression **mathematically identical** (since $\|V \tilde{W}\|_F^2 = \|\tilde{W}\|_F^2$ and $W^* \in \operatorname{span}(V)$!), while shrinking the parameter tensor from $d \times K$ to $r \times K$ and eliminating redundant nullspace coordinates from L-BFGS.

### Whitening as a scale axis: unifying temperature and covariance in $(\Sigma + \tau I)^{-1}$
Whitening and temperature are not separate tricks—they are **two faces of the same quadratic form**:
- In shrunk whitening, $\tilde{d}_\epsilon(x, x_i) = \sum_{r=1}^d \frac{\langle x - x_i, v_r \rangle^2}{\lambda_r + \epsilon\bar{\lambda}}$ assigns each eigenmode $v_r$ its own **per-direction temperature** $\tau_r = \lambda_r + \epsilon\bar{\lambda}$: warm (blurry) along high-variance boilerplate axes and cold (sharp) along subtle low-variance axes. Sweeping $\epsilon$ on a log-ladder is therefore a **spectral scale-space** interpolating smoothly from full Mahalanobis whitening ($\epsilon \to 0^+$) to isotropic cosine space ($\epsilon \to \infty$).
- Even cleaner, spatial scale ($\tau$) and spectral whitening naturally want to **move together**: warm scales should stay isotropic so global topic clusters remain intact, while cold scales (zooming into the ~5 nearest precedents that already share a template) benefit from whitening. Folding both into **one single 1-parameter scale operator** (with the active-subspace nullspace guard above):
  $$M_{\text{safe}}(\tau) = V \operatorname{diag}\!\left(\frac{1}{\lambda_r + \tau}\right) V^\top + \frac{1}{\bar{\lambda} + \tau}(I_d - V V^\top), \qquad w_i(x; \tau) \propto \exp\!\Bigl(-(x - x_i)^\top M_{\text{safe}}(\tau)(x - x_i)\Bigr)$$
  gives three regimes along a single 16-level ladder:
  1. **Warm ($\tau \gg \lambda_{\max}$):** reduces to **exact isotropic cosine SSLR** ($M_{\text{safe}}(\tau) \approx \frac{1}{\tau} I_d$).
  2. **Mid ($\bar{\lambda} \ll \tau \ll \lambda_{\text{boilerplate}}$):** caps dominant boilerplate modes at $1/\lambda_{\text{boilerplate}}$ while sharpening informative mid/fine axes at $1/\tau$.
  3. **Cold ($\tau \ll \bar{\lambda}$):** zooms into fine active modes at $1/(\lambda_r + \tau)$ while keeping unseen nullspace directions safely bounded at $1/\bar{\lambda}$.
- Under this operator, SSLR's signed contrast (`cold − warm`) becomes a **joint spatial + spectral band-pass filter**, subtracting the isotropic macro-topic background from the whitened local exception foreground.
- **Trade-off & within-class refinement:** Because total-covariance $M_{\text{safe}}(\tau)$ couples coldness to whitening everywhere, tasks needing *cold isotropic* readings (tight topic clusters living in top PCs, like Wikipedia chemistry) can blur slightly at cold levels. Using **within-class covariance $\Sigma_W$** in $M_{W,\text{safe}}(\tau) = (\Sigma_W + \tau I)^{-1}$ (preserving between-class topic axes at every scale) or placing $M_{\text{safe}}(\tau)$ as a second bank / BMA family alongside the isotropic ladder resolves that trade-off cleanly.

---

## 18. Graph resolvents (`234`) vs. Hadamard kernels: making manifold diffusion strictly inductive

Idea `234` (graph label propagation, [proto/ideas_s4.py](proto/ideas_s4.py)) iterates $F^{(t+1)} = \alpha S F^{(t)} + (1 - \alpha) Y_0$, which is simply the **Neumann series of the normalized graph-Laplacian resolvent**:

$$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y_0 = (1 - \alpha)\sum_{m=0}^{\infty} \alpha^m S^m Y_0, \qquad S = D^{-1/2} W D^{-1/2}$$

Comparing the two operators reveals why `234` was nearly orthogonal ($r = +0.09\text{–}0.12$) to every other bank and dominated curved topic manifolds (12/15 Wikipedia chemistry):
- **SSLR's temperature ladder** takes **entrywise (Hadamard) powers** $W^{\circ(1/\tau)}$ — changing the *Euclidean/chordal radius* in 1 hop.
- **Label propagation (`234`)** takes **matrix powers** $S^m$ — walking *multiple hops along the manifold* (capturing geodesic / diffusion distance!).

### Making `234` strictly inductive via Nyström diffusion & Krylov filters
`234` is currently transductive only because $S$ is built over $[X_s; X_v; X_t]$. Linear algebra gives an immediate **strictly inductive** counterpart (single-query online serving, zero test-set access):
1. Precompute the **stored-graph resolvent** (or a multi-hop **diffusion ladder** $m \in \{1, 2, 4, 8\}$) purely on $X_s$:
   $$\tilde{Y}_s^{(\alpha)} = (1 - \alpha)(I_n - \alpha S_{ss})^{-1} Y_s \quad \text{or} \quad \tilde{Y}_s^{(m)} = S_{ss}^m Y_s$$
   (Exact $n \times n$ Cholesky/CG solve takes $< 2$ ms at $n = 750$, and is even faster with low-rank Chebyshev polynomials of the graph Laplacian $T_m(L_{ss}) Y_s$!)
2. At query time, a single unseen query $x$ performs its normal 1-hop kernel read against these **manifold-diffused training labels**: $p_{\text{diff}}(x) = M(x, X_s)\,\tilde{Y}_s^{(\alpha)}$ (the **Nyström out-of-sample extension** of the resolvent!).
3. That turns `234` from a batch-only transductive trick into a **Track A strictly inductive multi-hop operator** that complements the 1-hop Hadamard temperature ladder!

---

## 19. Exploiting block-arrowhead Hessians: Newton + exact Woodbury ALO instead of L-BFGS

With a strictly convex quadratic penalty on $c$ (Direction 2 + Section 16's exact hyperplane $c = \frac{1}{L}\mathbf{1} + Q \theta$), the SSLR objective has a clean **block-arrowhead Gauss–Newton Hessian** $H(\Psi)$ over $\Psi = (W, b, \theta)$:

$$H = \begin{pmatrix} H_{WW} & H_{W\theta} \\ H_{W\theta}^\top & H_{\theta\theta} \end{pmatrix}$$

where:
- $H_{\theta\theta} \in \mathbb{R}^{(L-1)\times(L-1)}$ (or $r \times r$ with $r \approx 4\text{–}5$) is **tiny**.
- For each query $i$, the softmax Hessian block is $\operatorname{diag}(p_i) - p_i p_i^\top$, so $H_{WW}$ is **strictly positive definite** ($\succeq \lambda_W I$) with an exact low-rank-plus-diagonal dual representation in $\mathbb{R}^{n K}$ via the **Woodbury matrix identity**.
- By taking the **Schur complement** $S_{\theta\theta} = H_{\theta\theta} - H_{W\theta}^\top H_{WW}^{-1} H_{W\theta}$:
  1. **Damped Newton / Trust-Region Conjugate Gradient** converges to machine precision ($10^{-12}$) in **~6–10 iterations** instead of 1,500 ill-conditioned L-BFGS steps, completely invariant to whether 1 model or 48 models are fitted.
  2. **Exact Approximate Leave-One-Out (ALO)** for every training example $i$ follows from the diagonal blocks of the **hat matrix** $H^{-1}$ (evaluating the single-row downdate of the Schur-complement system without refitting $n$ times!), giving leak-free full-data BMA weights on all $n$ examples!
  3. **Exact Laplace Marginal Likelihood (Type-II ML):** The same log-determinant $\frac{1}{2}\log\det H(\lambda)$ gives an analytical **Occam factor** directly measuring the *effective degrees of freedom* $\gamma_{\text{eff}} = \operatorname{tr}\!\big(H^{-1}(H - \Lambda_{\text{prior}})\big)$ of $(W, b, \theta)$—replacing the crude `½ log₂ n` per-parameter count in [research/analyses.md §281](research/analyses.md) with the **exact information-geometric MDL parameter cost**!

---

## 20. Linear Algebra Mathematician priority matrix

| Priority | Mathematical upgrade | Structural flaw resolved | Expected computational & statistical payoff |
| --- | --- | --- | --- |
| **1** | **Exact hyperplane parameterization $c = \frac{1}{L}\mathbf{1} + Q\theta$ + class-centered SVD/Legendre scale basis** (Section 16) | Eliminates `SUM_RATIO = 100` artificial stiffness and $\kappa \sim 10^{14}$ Laplace-inversion ill-conditioning | **10–50× faster L-BFGS convergence**, exact `9999` vs. batch agreement, eliminates semi-convergence overfitting |
| **2** | **Active-subspace fractional whitening, within-class ($\Sigma_W$) whitening & unified covariance scale-space $M_{\text{safe}}(\tau)$** (Section 17) | Fixes $n < d$ nullspace blowup in `278`, unifies whitening with the $\tau$ ladder, and preserves discriminative topic eigenvalues | Stronger & safer `278` across both templated legal and topic families; joint spatial+spectral band-pass; $O(n^2 d)$ thin-SVD speed |
| **3** | **Inductive Nyström resolvent / Chebyshev graph-diffusion bank** (Section 18) | Removes `234`'s transductive `t.xt` requirement while preserving multi-hop geodesic signal | Brings `234`'s chemistry/topic gains into Track A (strictly inductive single-query serving) |
| **4** | **Dual row-space reduction ($X = \tilde{X} V^\top$) when $n < d$** (Section 17) | Removes redundant $d - n$ nullspace weights from primal LR/SSLR on small tasks & multi-encoder concat | Exact mathematical equivalence with smaller parameter tensors and cleaner conditioning |
| **5** | **Schur-complement Newton + Woodbury ALO + exact Laplace Occam factor** (Section 19) | Replaces 1,500-iter L-BFGS, 25% validation split waste, and crude `½ log₂ n` MDL count | Machine-precision convergence + full-data BMA + true effective-DoF MDL accounting |

---

# Part IV — Creative Research Mathematician Perspective

*When a simple empirical recipe keeps working across 29 encoders, 8 languages, images, tabular data, kNN-LM, and MoE routing—and simultaneously exhibits sharp, unexpected invariants like $\tau_{\text{peak}} / d_1 \approx 0.17$ and log-space beating linear-space by 6 bits—that is usually a sign that we have stumbled onto a canonical structure that already lives natively in several branches of pure mathematics. Translating `contmus` into harmonic analysis, nonlinear PDEs, information geometry, statistical physics, and tropical algebra explains **why** it works—and suggests five genuinely new constructions that aren't visible from the ML code alone.*

---

## 21. Cole–Hopf & Littlewood–Paley: why log-space contrast beats linear contrast by 6 bits

One of the sharpest empirical facts in [ContrastiveSoftmax.md §5e–5f](ContrastiveSoftmax.md) is that **signed linear-space contrast** $(1+m)p_{\text{low}} - m p_{\text{high}}$ fails catastrophically (costing 2.5–6.5 bits on NLU++ and $>6$ bits on Banking77), whereas **signed log-space contrast** $(1+m)\log p_{\text{low}} - m \log p_{\text{high}}$ wins cleanly. The usual explanation ("linear mixing can go negative") is only the symptom. The deeper mathematical reason is the **Cole–Hopf transformation** of nonlinear PDEs.

On the embedding manifold $\mathcal{M} \subset S^{d-1}$, the kernel reading at temperature $\tau = 2t$ is the **heat semigroup** applied to the empirical class measure $\mu_k$:

$$p_k(x, t) = (e^{t \Delta_{\mathcal{M}}} \mu_k)(x), \qquad \partial_t p_k = \Delta_{\mathcal{M}} p_k$$

1. **Linear-space contrast is the backward heat equation.** Subtracting a coarser scale in probability space, $p(t_1) - m p(t_2) \approx (1 - m)p - m \Delta t \cdot \Delta_{\mathcal{M}} p$, attempts to run the heat equation *backward in time*—the textbook example of a Hadamard-ill-posed PDE that amplifies high-frequency noise exponentially and destroys positivity.
2. **Log-space contrast is viscous Hamilton–Jacobi (Cole–Hopf) sharpening.** Let $u_k(x, t) = \log p_k(x, t)$. By the **Cole–Hopf identity**, $u_k$ satisfies the viscous Hamilton–Jacobi (KPZ) equation:
   $$\partial_t u_k = \Delta_{\mathcal{M}} u_k + \|\nabla u_k\|^2$$
   Taking a contrastive difference between scales in log-space approximates:
   $$u_k(x, t_1) + m\big(u_k(x, t_1) - u_k(x, t_2)\big) \approx u_k - m\,\Delta t\big(\Delta_{\mathcal{M}} u_k + \|\nabla u_k\|^2\big)$$
   Look at the nonlinear term $\|\nabla u_k\|^2$:
   - In the **interior of a pure class cluster**, $\nabla u_k \approx 0$, so log-space contrast leaves stable interior predictions untouched.
   - Right along a **class decision boundary**, $\|\nabla u_k\|^2$ is large, so the Cole–Hopf nonlinearity acts as a **boundary-localized shock sharpener**—while keeping $e^{u_k} > 0$ globally by construction!
3. **Littlewood–Paley frequency bands on the data manifold:** The dyadic temperature ladder $\tau_j = \tau_0 2^{j/2}$ is literally a **multiplicative Littlewood–Paley decomposition** of the conditional distribution across spatial frequency bands on $\mathcal{M}$.

---

## 22. Dual Bregman geometry: why SSLR + BMA is the unique right pair of geodesics

In Amari's information geometry of the probability simplex $\Delta^{K-1}$, there are two canonical dual straight lines ("geodesics") connecting probability distributions:
- **e-geodesics (exponential / log-linear):** $p \propto \prod_m p_m^{w_m}$ — flat in natural parameters $\theta = \log p$, minimizing **reverse KL** (finding the *intersection* of independent constraints).
- **m-geodesics (mixture / linear):** $p = \sum_m w_m p_m$ — flat in expectation parameters $p$, minimizing **forward KL** (exact expected code length in bits, optimal for *mutually exclusive hypotheses*).

This single duality explains two of the largest empirical gaps in the repository at once:
1. **Why Idea `325` (m-geodesic blend $(1-\lambda) p_{\text{LR}} + \lambda p_{\text{kNN}}$) lost to SSLR by `+0.0226` bits:** $W x$ (degree-1 linear feature) and the sharp kernel readings (high-degree Hadamard powers) are **complementary constraints** on the same example, not mutually exclusive hypotheses—combining them belongs on the **e-geodesic** (Product of Experts), not the m-geodesic!
2. **Why Idea `720` (m-geodesic BMA $\sum_m w_m p_m$ across 117 models) won by `−0.0109` bits and eliminated every losing family:** Competing hyperparameter tuples and bank families (`LR` vs. `ref` vs. `278` whitening) are **mutually exclusive hypotheses** about which model explains the task—combining them belongs strictly on the **m-geodesic**, where convexity of $-\log_2(\cdot)$ guarantees a strict Jensen reduction in bits!

### Creative extension: Amari $\alpha$-geodesic / tempered $q$-logarithm readings
The one fragility of the pure e-geodesic ($\log p$, $q \to 1$) is its **unbounded pole at $p \to 0$**: a single mislabelled neighbor or noisy bank can veto the entire product. Between the e-geodesic ($q \to 1$) and the m-geodesic ($q = 0$) lies the smooth 1-parameter **Tsallis / $q$-logarithm family**:

$$\ln_q(p) = \frac{p^{1-q} - 1}{1 - q}, \qquad \lim_{q \to 1} \ln_q(p) = \ln p, \quad \ln_0(p) = p - 1$$

Replacing $\log p_{kj}(x)$ with a slightly tempered $\ln_q(p_{kj}(x))$ ($q \in \{0.90, 0.95, 1.0\}$) preserves the boundary-sharpening power of the e-geodesic while **bounding the maximum negative veto** any noisy reading or outlier bank can inflict—especially valuable under real-world label noise (Part II, Section 10).

---

## 23. Spin-glass freezing & the Entropy-Matched ($N_{\text{eff}}$) Scale-Space Ladder

Section 3.8 of [research/paper.md](research/paper.md) derived $\tau_{\text{peak}} / d_1 \approx 2 / d_{\text{int}} \approx 0.17$ from nearest-neighbor order statistics. Seen through statistical physics, this is the **Random Energy Model (REM) glass-freezing phase transition** (Derrida 1981):

Near a query $x$ on a manifold of local intrinsic dimension $d_{\text{int}}(x)$, the number of stored points within squared radius $E = r^2$ scales as $N(E) \approx (E / d_1)^{d_{\text{int}}/2}$, so the **microcanonical entropy** is $S(E) = \ln N(E) \approx \frac{d_{\text{int}}}{2} \ln(E / d_1)$. Minimizing the **free energy** $F(E) = E - \tau S(E)$ gives the saddle-point radius:

$$\frac{\partial F}{\partial E} = 1 - \frac{\tau\, d_{\text{int}}(x)}{2 E} = 0 \implies E^* = \frac{\tau\, d_{\text{int}}(x)}{2}$$

Setting $E^* = d_1(x)$ recovers $\tau^*(x) = \frac{2}{d_{\text{int}}(x)}\, d_1(x)$:
- **$\tau < \tau^*(x)$ (frozen / glass phase):** Boltzmann weights condense onto 1–2 nearest neighbors (high variance).
- **$\tau > \tau^*(x)$ (melted / paramagnetic phase):** weights delocalize across the entire dataset (high bias).
- **$\tau = \tau^*(x)$ (critical point):** optimal trade-off—sitting right at the phase boundary!

### The hidden flaw in fixed-$\tau$ ladders *and* in failed local-bandwidth ideas (`2`, `3`, `4`, `89`)
On real datasets, **both** local spacing $d_1(x)$ **and** local intrinsic dimension $d_{\text{int}}(x)$ vary dramatically across queries! A boilerplate template cluster (*Diversity*) lies on a nearly flat $d_{\text{int}} \approx 3$ sheet ($\tau^*/d_1 \approx 0.67$), whereas a dense semantic topic lies on a $d_{\text{int}} \approx 18$ manifold ($\tau^*/d_1 \approx 0.11$). Ideas `2`, `3`, `4`, and `89` only normalized by $d_k(x)$—correcting for *density* while remaining blind to *local intrinsic dimension*!

### The canonical, parameter-free invariant: an **Entropy-Matched ($N_{\text{eff}}$) Ladder**
On *any* metric space, of *any* density and *any* local intrinsic dimension, there is a unique coordinate that makes every query sit at the exact same distance from the glass transition: the **effective neighbor count** $N_{\text{eff}} = \exp(H(w))$, where $H(w) = -\sum_i w_i \ln w_i$ is the Shannon entropy of the softmax attention weights $w_i(x; \tau) \propto e^{-d(x, x_i)/\tau}$.

Instead of a fixed ladder of temperatures $\tau_1 < \dots < \tau_{16}$, define a **universal perplexity ladder** of target effective neighbor counts:

$$N_{\text{eff}} \in \{1.5,\; 2,\; 3,\; 5,\; 8,\; 12,\; 20,\; 35,\; 60,\; 100,\; 200,\; \dots\}$$

and for each query $x$ and level $j$, solve the strictly monotone 1-D equation:

$$H\big(w(x; \tau_j(x))\big) = \ln N_{\text{eff}, j}$$

(Because $\frac{\partial H}{\partial (1/\tau)} = -\frac{1}{\tau} \operatorname{Var}_{w}(d) < 0$ is strictly monotone and smooth, 6 vectorized Newton steps on $\log \tau$ find $\tau_j(x)$ to $10^{-12}$ with **zero learned parameters**!)

**Why this construction is extraordinary:**
1. **Triple invariance:** Automatically invariant to global encoder scale (no need to discover `0.17` per encoder!), local density variations (`varscale`), *and* local intrinsic dimension variations (low-$d_{\text{int}}$ templates vs. high-$d_{\text{int}}$ topics).
2. **Exact physical interpretability:** Every weight $c_j$ now has a universal, dimension-free meaning a common person can understand: *"weight $c_j$ is how much the model trusts the vote of the $N_{\text{eff},j}$ closest precedents"* (e.g., `+1.2` on the 5 closest precedents minus `0.2` on the 60-neighbor background).
3. **Eliminates encoder-specific ladder shifts:** BGE, MiniLM, images, tabular data, and fine-tuned models all peak at the **exact same level** ($N_{\text{eff}} \approx 5$)!

---

## 24. Tropical (max-plus) algebra: why hardening broke, and how free-energy scaling fixes it

In [ContrastiveSoftmax.md §5](ContrastiveSoftmax.md) and [RulesToCode.md §3](RulesToCode.md), **hardening** ($\tau_{\text{low}} \to 0$) destroyed the contrastive models (blowing up from 0.08 to 0.5–9.4 bits). That blocked the project's original dream of annealing soft tables into crisp, exhaustively verifiable `if/else` Voronoi rules.

**Tropical algebra reveals the exact missing factor of $\tau$:**
Consider the log-sum-exp reading $\log p(k \mid x; \tau) = \log\sum_{i: y_i=k} e^{-d_i/\tau} - \log\sum_i e^{-d_i/\tau}$. As $\tau \to 0^+$:

$$-\tau \log p(k \mid x; \tau) \;\longrightarrow\; \min_{i:\, y_i = k} d(x, x_i) - \min_{i} d(x, x_i) \;\in\; [0, \infty)$$

This is a finite, Lipschitz-continuous **tropical polynomial** (the exact excess distance to the nearest key of class $k$!).
- Without multiplying by $\tau$, $\log p(k \mid x; \tau)$ diverges as **$-O(1/\tau)$** as $\tau \to 0$! So forming $(1+m)\log p_{\text{low}} - m \log p_{\text{high}}$ multiplies a diverging $1/\tau_{\text{low}}$ singularity by $(1+m)$, causing catastrophic infinite-bit blowups on any boundary error!
- **The Tropical / Free-Energy Scale-Space formulation:** Express the multi-scale combination in **Helmholtz free energies** $\Phi_k(x; \tau) = -\tau \log p(k \mid x; \tau)$ (divided by a single finite global output temperature $\beta^{-1}$):
  $$z_k(x) = b_k + w_k^\top x - \beta \sum_j \tilde{c}_j\, \Phi_k(x; \tau_j)$$
  Now taking the hardening limit $\tau_1 \to 0^+$ is **smooth, finite, and Lipschitz-bounded**: the sharp term converges cleanly to the **exact Voronoi margin distance** $d_{\min,k}(x) - d_{\min}(x)$, turning hardened `contmus` into a **verifiable piecewise-quadratic / polyhedral decision system** whose hardening gap is genuinely small and certifiable!

---

## 25. A 3-line monotonicity theorem for Multi-Temperature Attention (`365` vs. `366`) and length extrapolation

One of the most intriguing results in [research/paper.md §5.5](research/paper.md) is that in TinyLM, Differential Transformer attention (`366`) lowered perplexity (`1.4924` bpc) but **collapsed associative recall to `0.1135`**, whereas signed multi-temperature attention (`365`) improved perplexity (`1.5031` vs. `1.5121`) while **keeping associative recall at `0.9965`**.

**Theorem (Induction-Peak Preservation under Shared-Logit Contrast):**
Let $\ell \in \mathbb{R}^T$ be a head's pre-softmax attention logits with a unique maximum (the exact induction/copy match) $i^* = \arg\max_j \ell_j$, and let $A(s) = \operatorname{softmax}(s \ell)$ for inverse temperature $s > 0$. Then:

$$\frac{d}{ds} A_{i^*}(s) = A_{i^*}(s)\Big(\ell_{i^*} - \mathbb{E}_{A(s)}[\ell]\Big) > 0$$

Hence $A_{i^*}(s)$ is **strictly increasing** in $s$. For *any* signed multi-temperature head $\tilde{A} = \sum_m c_m A(s_m)$ with dominant cold weight $c_1 > 0$ at $s_1 > s_2$ (e.g., $c_1 A(s_1) - c_2 A(s_2)$ with $c_1 > c_2 > 0$):

$$\tilde{A}_{i^*} = c_1 A_{i^*}(s_1) - c_2 A_{i^*}(s_2) > (c_1 - c_2)\, A_{i^*}(s_1) > 0$$

**Why `366` fails where `365` succeeds:** Sharing the *same* $Q K^\top$ forces the cold scale $s_1$ to dominate the warm scale $s_2$ at the argmax token $i^*$—making it **algebraically impossible** for the negative surround to cancel out an induction head! Differential Attention uses two decoupled maps $\ell^{(1)} = Q_1 K_1^\top$ and $\ell^{(2)} = Q_2 K_2^\top$, which have no monotonicity invariant and can destructively annihilate the induction spike whenever $\ell^{(2)}_{i^*}$ is large.

**Creative leap — Context-Length-Invariant Entropy-Matched Attention:**
Standard attention suffers from **entropy drift** as sequence length $T$ grows from $10^3$ to $10^6$ (background tokens accumulate $O(T)$ mass in the denominator, diluting the induction peak). Combining Section 23's **entropy-matched temperature** with `365`—setting each head's base inverse temperature $s_0(q)$ per query so that $H(\operatorname{softmax}(s_0(q)\,\ell)) = \ln N_{\text{eff}}$ and reading at $(2 s_0, s_0, \frac{1}{2} s_0)$—gives an attention mechanism that is **provably invariant to context length $T$** and preserves induction spikes at arbitrary sequence lengths!

---

## 26. Universal switching distributions: the minimax-optimal bridge back to `DESIGN.md`

In [DESIGN.md §1](DESIGN.md), the stated north star was **prequential universal coding** (MDL). Right now, exact BMA (`720`) achieves static Bayesian regret $\le \log G$ against the best *fixed* model on a stationary dataset, while streaming drift (`220`) had to pick a single ageing horizon $H = 500$ by hand.

Universal coding theory offers a 10-line upgrade that unifies both: the **Switching Distribution / Fixed-Share Forecaster** (Herbster–Warmuth; van Erven, Grünwald & de Rooij). Maintain a posterior $w_t(m)$ over a small bank of experts—say, `LR` + `SSLR` at multiple ageing horizons $H \in \{100, 500, 2000, \infty\}$—and after each observed label $y_t$, update:

$$w_t^{\text{post}}(m) \propto w_t(m)\, p_m(y_t \mid x_t), \qquad w_{t+1}(m) = (1 - \eta_t)\, w_t^{\text{post}}(m) + \frac{\eta_t}{M}$$

(with switching rate $\eta_t = \frac{1}{t + 1}$ for stationary-with-catch-up regimes, or constant $\eta$ for drifting streams).
- **Exact minimax guarantee:** If the real-world data stream undergoes $S$ abrupt regime shifts (policy change, new product launch, domain drift), the prequential code length of the Switching Forecaster tracks the **oracle sequence of best experts** within at most $(S + 1)\log M + S \log(n/S)$ bits—automatically choosing long memory ($H = \infty$) when the world is stable, snapping to short memory ($H = 100$) within a few samples of a sudden drift, and falling back to LR whenever templates dominate!

---

## 27. Creative Mathematician's five moonshot experiments

| # | Construction | Mathematical origin | Concrete test & falsifiable prediction |
| --- | --- | --- | --- |
| **1** | **Entropy-Matched ($N_{\text{eff}}$) Scale-Space Ladder** (Section 23) | REM spin-glass freezing + Riemannian invariance | Replace fixed $\tau_j$ with exact $H(w(x;\tau)) = \ln N_{\text{eff},j}$ (zero free parameters). Predicts **universal peak at $N_{\text{eff}} \approx 5$** across BGE, MiniLM, `img`, `tab`, `pair`, and `minilm_ft`, beating fixed $\tau_j$ on `varscale` and mixed-$d_{\text{int}}$ legal/topic tasks. |
| **2** | **Tempered $q$-Log Reading ($\alpha$-geodesic)** (Section 22) | Amari $\alpha$-connections / Tsallis $\ln_q$ | Test $q \in \{0.90, 0.95, 1.0\}$ inside SSLR on MTEB + 10% label-noise stress test. Predicts equal bits on clean MTEB and large robustness wins under 10–20% mislabelled precedents. |
| **3** | **Tropical Free-Energy Hardening ($\Phi_k = -\tau \log p_k$)** (Section 24) | Tropical (max-plus) algebra / Helmholtz free energy | Re-run synthetic + MTEB hardening ($\tau_1 \to 0^+$) in free-energy coordinates. Predicts smooth convergence to finite Voronoi-margin rules without the 0.5–9.4 bit blowup of unscaled log-contrast. |
| **4** | **Entropy-Matched Multi-Temperature Attention** (Section 25) | Monotonicity of $\operatorname{softmax}(s\ell)$ + length invariance | Test shared-$QK^\top$ multi-temp attention (with $s_0(q)$ matched to target entropy) vs. standard & Differential Attention on associative recall and $4\times\text{–}16\times$ context-length extrapolation. |
| **5** | **Online Switching-BMA over Ageing Horizons** (Section 26) | Universal coding / Fixed-Share switch distribution | Run online prequential evaluation on `220_stream` + synthetic regime-switch streams over `{LR, SSLR(H=100, 500, 2000, ∞)}`. Predicts beating every fixed horizon $H$ simultaneously with zero validation split. |

---

# Part V — Differential & Riemannian Geometry Perspective

*From the viewpoint of Riemannian geometry, every unit-normalized embedding dataset is a finite sample from an unknown curved submanifold $\mathcal{M}^{d_{\text{int}}} \hookrightarrow S^{d-1}$ embedded inside a high-dimensional round sphere. Looking at `contmus` through heat-kernel asymptotics, curvature, pullback metrics, and tangent bundles reveals **why** chordal cosine distance distorts certain tasks, **what** the signed two-temperature contrast is actually cancelling, and how pure geometry yields zero-parameter upgrades that cannot overfit.*

---

## 28. Minakshisundaram–Pleijel asymptotics: the hidden sampling-density drift & Coifman–Lafon cancellation

In [proto/sslr.py](proto/sslr.py), `contmus` reads the memory with an isotropic ambient Gaussian kernel $K_\tau(x, y) = e^{-\|x - y\|^2 / \tau}$ on $S^{d-1}$. When data points $x_i$ are drawn from a non-uniform sampling density $\rho(y)$ on an embedded Riemannian submanifold $(\mathcal{M}^{d_{\text{int}}}, g) \hookrightarrow S^{d-1}$, the **Minakshisundaram–Pleijel / Coifman–Lafon heat-kernel expansion** gives, as $\tau \to 0^+$:

$$\frac{\int_{\mathcal{M}} K_\tau(x, y)\, f(y)\, \rho(y)\, dV_g(y)}{\int_{\mathcal{M}} K_\tau(x, y)\, \rho(y)\, dV_g(y)} = f(x) + \frac{\tau}{4}\Big(\underbrace{\Delta_{\mathcal{M}} f(x)}_{\text{intrinsic geometry}} + \underbrace{2\,\langle \nabla \log \rho(x),\, \nabla f(x) \rangle}_{\text{spurious sampling-density drift}}\Big) + O(\tau^2)$$

Look closely at the second term inside the bracket: **ordinary Nadaraya–Watson / softmax attention does NOT compute intrinsic Riemannian diffusion $\Delta_{\mathcal{M}} f$!** It computes a **drifted Fokker–Planck operator** whose drift $2\nabla \log \rho$ systematically drags every query's prediction uphill toward **dense sampling hubs** (majority classes, frequent boilerplate phrasings, popular sub-topics).

### Two zero-parameter Riemannian fixes (and why they differ from failed `88`)
Idea `88` (CSLS hubness correction) subtracted a *linear* mean-similarity offset in cosine space—warping local distances—and lost (`+0.0054`). Differential geometry gives the **exact operator-theoretic fix**:

1. **Coifman–Lafon $\alpha$-Anisotropic Kernel Normalization (2 lines of code, 0 learned parameters):**
   Define local kernel density $q_\tau(x_i) = \sum_{m \neq i} K_\tau(x_i, x_m)$ on the stored set and reweight the kernel by the **source density** before row-normalizing:
   $$\tilde{K}_\tau^{(\alpha)}(x, x_i) = \frac{K_\tau(x, x_i)}{q_\tau(x_i)^\alpha}, \qquad \alpha \in \{0,\; \tfrac{1}{2},\; 1\}$$
   *(The query factor $q_\tau(x)^{-\alpha}$ cancels automatically under row-normalization!)*
   By the **Coifman–Lafon theorem (2006)**, setting **$\alpha = 1$ cancels the $2\langle \nabla \log \rho, \nabla f \rangle$ drift term identically**, recovering the **pure intrinsic Laplace–Beltrami operator $\Delta_{\mathcal{M}}$** independent of how unevenly examples were sampled! Setting $\alpha = \frac{1}{2}$ yields Fokker–Planck equilibrium. Because $q_\tau(x_i)$ is precomputed purely on stored points, this is **strictly inductive (Track A)** and directly boosts rare/sparse classes without any extra parameters.
2. **Sinkhorn / Bistochastic Schrödinger-Bridge Normalization:**
   Alternating row- and column-normalizations of $K_\tau$ on the stored set finds the unique diagonal scaling $D^{-1} K_\tau D^{-1}$ whose row and column sums are all equal to $1$ (the **entropic optimal transport** projection onto doubly stochastic Markov operators). Geometrically, this enforces uniform stationary measure across all stored precedents—preventing high-degree hubs from monopolizing attention mass.

---

## 29. Contrastive softmax *is* Riemannian Richardson Extrapolation of the heat semigroup

Why did the two-temperature learned weights on Banking77 ([ContrastiveSoftmax.md §5e](ContrastiveSoftmax.md)) spontaneously land at **$(+1.6, -0.6)$** and **$(+1.5, -0.5)$** for $(\tau, 2\tau)$?

Look back at the Riemannian heat expansion above (with Coifman–Lafon $\alpha = 1$, or on a locally uniform patch):

$$T_\tau f(x) = f(x) + \frac{\tau}{4}\,\Delta_{\mathcal{M}} f(x) + O(\tau^2)$$

Now take **Richardson extrapolation** between scale $\tau$ and scale $2\tau$:

$$2\, T_\tau f(x) - 1\, T_{2\tau} f(x) = f(x) + \Big(2\cdot\frac{\tau}{4} - 1\cdot\frac{2\tau}{4}\Big)\Delta_{\mathcal{M}} f(x) + O(\tau^2) = f(x) + O(\tau^2)!$$

**The leading $O(\tau)\,\Delta_{\mathcal{M}} f(x)$ curvature/Laplacian bias vanishes identically!**
- In nonparametric geometry on curved manifolds, forming $(1+m) T_\tau - m T_{2\tau}$ upgrades a **2nd-order kernel** (bias $O(\tau)$) into a **4th-order ("twicing") kernel** (bias $O(\tau^2)$)!
- Exact bias cancellation occurs at $(+2, -1)$; trading off finite-sample variance pulls the optimal weights slightly back toward **$(+1.5, -0.5)$**—matching the observed Banking77 weights almost to the decimal!
- **Geometric consequence:** When $m$ is viewed as a **bias-cancellation order**, we immediately see why **extrinsic curvature / sharp ridges** (where $\Delta_{\mathcal{M}} f$ is huge, as in 77-intent Banking77 and kNN-LM!) benefit strongly from negative surround, whereas **flat linear functions** ($\Delta_{\mathcal{M}} f = 0$, already handled by $W x$!) do not—and why **3-scale Richardson extrapolation** ($\tau, 2\tau, 4\tau$) is the natural higher-order limit before variance overtakes bias.

---

## 30. Pullback Fisher–Rao geometry: warping space along decision boundaries with zero learned metric parameters

A frozen sentence encoder $\phi: \mathcal{X} \to S^{d-1}$ equips text with the **isotropic round metric $g_0 = I_d$**, which treats a 1° shift in boilerplate wording identically to a 1° shift in legal liability. Metric learning (`81`) tried to fix this by learning a free linear map and blew up (`+0.1315` bits) from overfitting.

Riemannian information geometry provides a **parameter-free, task-adapted Riemannian metric tensor** already sitting inside SSLR's own linear head!

1. **The Fisher–Rao metric on the probability simplex:** Under the square-root map $\xi_k(p) = \sqrt{p_k}$, the simplex $\Delta^{K-1}$ is isometric to the positive orthant of the round sphere $S^{K-1}_+$, with **exact Fisher–Rao geodesic distance**:
   $$d_{\text{FR}}(p, q) = 2\arccos\!\left(\sum_{k=1}^{K} \sqrt{p_k\, q_k}\right)$$
2. **Pulling $g_{\text{FR}}$ back to $S^{d-1}$ via $p_{\text{LR}}(y \mid x)$:**
   The out-of-fold logistic regression map $x \mapsto p_{\text{LR}}(y \mid x) = \operatorname{softmax}(W x + b)$ pulls back the Fisher–Rao metric onto the embedding manifold as a **point-dependent Riemannian metric tensor**:
   $$G_{\text{FR}}(x) = J_z(x)^\top \operatorname{Cov}_{p_{\text{LR}}(x)}(Y)\, J_z(x) = W^\top \Big(\operatorname{diag}(p_{\text{LR}}(x)) - p_{\text{LR}}(x)\,p_{\text{LR}}(x)^\top\Big) W$$
   Look at the geometry of $G_{\text{FR}}(x)$:
   - Inside a **confident class interior**, $\operatorname{Cov}_{p}(Y) \approx 0$: the metric **contracts**, collapsing irrelevant intra-class noise to zero distance.
   - Across a **decision boundary** between classes $a$ and $b$, $\operatorname{Cov}_{p}(Y)$ peaks along $(w_a - w_b)$: the metric **stretches space orthogonally to the boundary**, pushing opposite-label *Diversity* templates far apart while collapsing shared boilerplate in $\ker(W)$!
3. **Zero-overfit Hybrid Pullback Metric Bank:**
   Combine the ambient spherical metric with the pullback Fisher–Rao geodesic distance using just **1 scalar weight $\beta \in \{0.25, 0.5, 0.75\}$**:
   $$d_{\text{pull}}^2(x, x_i) = (1 - \beta)\, d_{\text{chord}}^2(x, x_i) + \beta\, d_{\text{FR}}^2\big(p_{\text{LR}}(x),\, p_{\text{LR}}^{\text{oof}}(x_i)\big)$$
   Unlike `81`, this adds **zero new metric parameters**, is strictly inductive, and directly injects the exact Fisher–Rao curvature of the task into the memory lookup.

---

## 31. Negative curvature ($\mathbb{H}^d$) and Gromov $\delta$-hyperbolicity: matching geometry to hierarchical taxonomies

Look at SSLR's biggest winning families: **Wikipedia Chemistry** (hierarchical scientific subfields), **ArXiv**, **DBpedia**, **CUAD** (legal clause taxonomy), and **Banking77** (tree of sub-intents).

By a classical theorem of **Gromov**, trees and hierarchical taxonomies have **exponentially growing ball volumes** ($V(r) \sim b^r$), whereas the round sphere $S^{d-1}$ ($\kappa > 0$) and flat $\mathbb{R}^d$ ($\kappa = 0$) only have polynomial volume growth ($r^{d_{\text{int}}}$). Forcing a deep hierarchy onto a positive-curvature sphere compresses distinct leaf classes together!

In **hyperbolic space $\mathbb{H}^d_c$** (constant negative sectional curvature $-c < 0$, e.g., the Poincaré ball $\mathbb{B}^d_c = \{u \in \mathbb{R}^d : c\|u\|^2 < 1\}$), ball volume grows exponentially, and the Riemannian distance is:

$$d_{\mathbb{H}}(u, v) = \frac{1}{\sqrt{c}} \operatorname{arccosh}\!\left(1 + 2c\,\frac{\|u - v\|^2}{(1 - c\|u\|^2)(1 - c\|v\|^2)}\right)$$

**Two remarkable consequences for `contmus`:**
1. **Curvature automatically implements "defaults near the center, sharp exceptions at the leaves":**
   Map centered (or unnormalized `minilm_raw` / BGE) embeddings into the Poincaré ball via the exponential map at the origin, $u = \exp_0^c(v) = \tanh(\sqrt{c}\|v\|)\frac{v}{\sqrt{c}\|v\|}$ (where radial distance $\|u\|$ naturally encodes specificity relative to the corpus centroid $\mu$!). Because of the conformal factor $(1 - c\|u\|^2)^{-1}$, **a single temperature $\tau$ automatically creates wide neighborhoods near the general centroid (defaults) and razor-sharp neighborhoods near the boundary (specific leaf exceptions)**—embodying [RulesToCode.md](RulesToCode.md) directly in negative sectional curvature!
2. **Gromov $\delta$-hyperbolicity as a zero-label geometric task diagnostic:**
   For any 4 stored points $(x, y, z, w)$, compute the Gromov 4-point hyperbolicity defect $\delta$ (how close the metric is to a tree). This immediately tells us **before training** which tasks are tree-like ($\delta$ small $\implies$ hyperbolic bank $\mathbb{H}^d_c$ wins) vs. flat/Euclidean ($\delta$ large, e.g., *Diversity* $\implies$ Euclidean/whitened bank wins).

---

## 32. Discrete Ollivier–Ricci curvature & unsupervised Ricci flow on the memory graph

Every failed memory-editing (`221`, `223`, `224`) and gating idea (`29`–`31`, `186`) inspected only **0-dimensional** point features (1-NN distance, entropy, margin). In Riemannian geometry, the intrinsic distinction between **the interior of a semantic cluster** and **a bridge across a class boundary** is **2nd-order Ricci curvature**!

On the stored $k$-NN memory graph, the **Ollivier–Ricci curvature** of an edge $(x_i, x_j)$ compares the **1-Wasserstein (Optimal Transport) distance** between their local neighbor clouds $\mu_i = w(x_i; \tau)$ and $\mu_j = w(x_j; \tau)$ against the direct distance $d(x_i, x_j)$:

$$\kappa_{\text{OR}}(x_i, x_j) = 1 - \frac{W_1(\mu_i, \mu_j)}{d(x_i, x_j)}$$

- **$\kappa_{\text{OR}} > 0$ (positively curved community):** $x_i$ and $x_j$ share tightly knit neighbors—they belong to the **same topic island**, so smoothing across $(x_i, x_j)$ is safe and reduces variance.
- **$\kappa_{\text{OR}} < 0$ (negatively curved bottleneck / fold shortcut):** their neighborhoods diverge—edge $(x_i, x_j)$ either crosses a **class boundary** or shortcuts across an **extrinsic fold** of $\mathcal{M}$ (like opposite-label *Diversity* templates!). Smoothing across it blurs classes together.

**Unsupervised Discrete Ricci Flow (2–3 steps, zero label overfitting):**
Deforming the stored graph metric via discrete Ricci flow (Ni–Lin–Luo–Gao),

$$d^{(t+1)}(x_i, x_j) = \big(1 - \eta\,\kappa_{\text{OR}}^{(t)}(x_i, x_j)\big)\, d^{(t)}(x_i, x_j)$$

**contracts intra-cluster distances ($\kappa_{\text{OR}} > 0$) and stretches cross-boundary bottlenecks ($\kappa_{\text{OR}} < 0$)** purely from unsupervised manifold geometry! Feeding the Ricci-flowed distances (or fast **Forman–Ricci** combinatorial curvature as a cheap surrogate) into the memory bank separates folded clusters without ever touching a training label.

---

## 33. Tangent-bundle (1st-order jet) smoothing & product-manifold geometry of multi-bank SSLR

### 1. From 0-th order point lookup to 1st-order tangent-bundle lookup on $S^{d-1}$
Standard key–value attention is a **0-th order (locally constant)** smoother on $S^{d-1}$: a stored precedent $x_i$ casts the same vote regardless of *which direction* the query $x$ approaches from. When class probabilities vary smoothly across a boundary (e.g., continuous signals in [ContrastiveSoftmax.md §6b](ContrastiveSoftmax.md), or numeric thresholds like the $75,000 amount-in-controversy in *Diversity*), a 0-th order smoother suffers $O(\sqrt{\tau})$ boundary bias at the edge of the data support.

Mapping neighbors into the **Riemannian tangent space** $T_x S^{d-1}$ via the spherical logarithmic map:

$$v_i = \operatorname{Log}_x(x_i) = \frac{\theta_i}{\sin \theta_i}\big(x_i - \langle x, x_i \rangle x\big) \in T_x S^{d-1}$$

and applying **Riemannian Local-Linear weighting** (adjusting $w_i$ on the local low-rank tangent PCA so that $\sum_i \tilde{w}_i v_i = 0$) cancels first-order boundary bias—upgrading `contmus` from a scalar table on $\mathcal{M}$ to a **1st-order jet on the tangent bundle $T\mathcal{M}$**.

### 2. Why multi-bank SSLR (`93`, `504`, `508`) beats vector concatenation (`269`): Product-Manifold Heat Kernels
In [research/synthesis_2026-12-15.md](research/synthesis_2026-12-15.md), concatenating BGE and MiniLM into one vector (`269`) degraded BGE by `+0.0171` bits, whereas keeping them as separate log-space banks (`93`, `504`, `508`) won cleanly. Riemannian geometry explains why:

On a **Riemannian product manifold** $\mathcal{M}_{\text{prod}} = \mathcal{M}_1 \times \mathcal{M}_2 \times \dots \times \mathcal{M}_B$ (dense BGE $\times$ MiniLM $\times$ char $n$-grams $\times$ MaxSim $\times$ whitened space) with per-factor diffusion times $(\tau_1, \dots, \tau_B)$, the **exact heat kernel factorizes as a product**:

$$K_{\mathcal{M}_{\text{prod}}}\big((x^{(1)},\dots,x^{(B)}),\, (y^{(1)},\dots,y^{(B)})\big) = \prod_{b=1}^{B} K_{\mathcal{M}_b}\big(x^{(b)}, y^{(b)}; \tau_b\big)$$

Taking logarithms turns the product-manifold heat kernel into an **additive sum of per-bank log-readings** with independent per-factor scales $\tau_b$—preserving each view's native intrinsic dimension $d_{\text{int},b}$ and curvature, whereas flat vector concatenation forces all views into one isotropic ambient sphere!

---

## 34. Differential & Riemannian Geometry priority matrix

| Priority | Geometric construction | Geometric defect cured | Concrete experiment & falsifiable prediction |
| --- | --- | --- | --- |
| **1** | **Coifman–Lafon $\alpha$-anisotropic normalization** ($\tilde{K}_\tau = K_\tau / q_\tau(x_i)^\alpha$, $\alpha \in \{0.5, 1\}$) + Sinkhorn bistochastic kernel (Section 28) | Cancels the $2\langle\nabla\log\rho, \nabla f\rangle$ sampling-density drift pulling predictions toward majority hubs | 2-line Track A test on MTEB (0 learned params). Predicts consistent gains on class-imbalanced and rare-class tasks where `88` (CSLS) failed. |
| **2** | **Pullback Fisher–Rao Metric Bank** ($d_{\text{pull}}^2 = (1-\beta)d_{\text{chord}}^2 + \beta\, d_{\text{FR}}^2(p_{\text{LR}}(x), p_{\text{LR}}^{\text{oof}}(x_i))$) (Section 30) | Replaces isotropic spherical metric with boundary-stretched, boilerplate-collapsed task geometry without overfitting | Track A bank added alongside `0` / inside `508`. Predicts large gains on *Diversity*, *ContractNLI*, and *SCDBP* with zero extra metric parameters. |
| **3** | **Gromov $\delta$-hyperbolicity audit + Poincaré Hyperbolic Bank ($\mathbb{H}^d_c$)** (Section 31) | Eliminates spherical distortion on tree/taxonomy tasks; encodes defaults-near-origin / exceptions-near-boundary via negative curvature | Measure $\delta$-hyperbolicity across 100 MTEB tasks + test Poincaré bank (`c ∈ {0.1, 0.5, 1.0}`) on centered/raw embeddings. Predicts gains concentrated on lowest-$\delta$ hierarchical families (WikiChem, ArXiv, DBpedia, Banking77). |
| **4** | **Unsupervised Ollivier–Ricci / Forman–Ricci Flow (2 steps)** (Section 32) | Stretches cross-boundary bottlenecks & extrinsic folds ($\kappa_{\text{OR}} < 0$) while tightening coherent clusters ($\kappa_{\text{OR}} > 0$) | Precompute 2-step discrete Ricci flow on stored $k$-NN graph (Track A inductive via Nyström). Predicts cleaner separation on folded topic and legal manifolds without label leakage. |
| **5** | **Riemannian Local-Linear Tangent-Bundle Smoothing** ($\operatorname{Log}_x(x_i) \in T_x S^{d-1}$) (Section 33) | Cancels $O(\sqrt{\tau})$ boundary/gradient bias of 0-th order Nadaraya–Watson | Test first on continuous-signal soft LUTs (`ContrastiveSoftmax.md §6b`) and tabular/threshold tasks (`tab`, *Diversity*). Predicts steep error reductions at support boundaries and linear thresholds. |

---

# Part VI — Beyond Whitening: Nineteen Axes of Scale

*Triggered by the realization in Section 17 that temperature $\tau$ and covariance whitening $\epsilon$ unify into one operator $(\Sigma + \tau I)^{-1}$, this section synthesizes what **else** acts as a scale axis in machine learning—framed as a fireside exchange among four foundational researchers (Stéphane Mallat, Bernhard Schölkopf, Geoffrey Hinton, and Michael I. Jordan) and distilled into a nine-axis taxonomy for `contmus`.*

---

## 35. Fireside synthesis: Mallat, Schölkopf, Hinton, and Jordan on Scale-Space

- **Compositional & linguistic granularity (Mallat):** Scale is not only blurring a single vector in $\mathbb{R}^{768}$. Character 3–5-grams (`95`) $\to$ ColBERT token MaxSim (`270`) $\to$ full-document BGE embeddings form a **compositional wavelet pyramid**: sentence pooling discards localized lexical/phrase spikes, which fine-granularity banks recover as high-frequency detail. Likewise, **graph diffusion hops** ($S^1, S^2, S^4, S^8$ in `234`) form a **topological diffusion-time scale** along the curved manifold rather than 1-hop chordal blurring.
- **Fast-vs-slow plasticity & output "dark knowledge" (Hinton):** Inside SSLR, $W x$ acts as **slow weights** (global compressed rules) while the precedent memory acts as **fast weights** (instant hot-patching `217`, unlearning `218`, and temporal ageing half-life $H$ in `220` forming a **temporal scale-space**). Transformer **depth** (`263`, layer 3 vs. layer 6) supplies a syntactic-to-semantic scale axis, and **output softmax temperature** exposes hierarchical "dark knowledge" among runner-up classes on the *label* side—mirroring hyperbolic hierarchy on the *input* side.
- **Regularization & causal invariance scales (Schölkopf):** L2 regularization $\lambda = 1/(2Cn)$ in logistic regression acts on data covariance through $\Sigma(\Sigma + \lambda I)^{-1}$—literally a **regularization / RKHS smoothness scale** (which full-grid BMA `720`/`721` integrates over). Meanwhile, subtracting per-language or per-domain mean vectors (`401`–`419`, winning 24/24 by −0.082 bits) is a contrastive filter along an **environment / invariance scale**, stripping domain-specific nuisance modes to isolate invariant meaning.
- **Evidence, Dirichlet concentration & capacity scales (Jordan):** Sample size $N$, effective neighbor count $N_{\text{eff}}$, and Dirichlet/Pitman–Yor concentration $\alpha$ form a **statistical resolution scale** (as $N$ grows, optimal $\tau$ shrinks from `22.6` at $n=30$ to `0.5` at $n=3{,}000$). Matryoshka prefix truncation (`mrl`, dims $64 \to 768$) adds a **dimensional capacity scale** inside one embedding.
- **Unifying principle across all axes:** Whenever an ordered resolution knob exists, **contrast (`fine − coarse`)** isolates genuinely new information at that scale, and **Bayesian integration (`BMA`)** over scales beats single-point validation selection in low-data regimes.

## 36. Taxonomy of the nine scale axes in `contmus`

| Scale axis | The knob | Where it appears in `contmus` | What `fine − coarse` contrast isolates |
| --- | --- | --- | --- |
| **1. Spatial / kernel radius** | Temperature $\tau$ (or $N_{\text{eff}}$) | 16-level ladder (`sslr.py`) | Local precedent exceptions beyond the neighborhood default |
| **2. Spectral / covariance** | Shrinkage $\epsilon$ in $(\Sigma + \epsilon I)^{-1}$ | Shrunk whitening (`278`), $M_{\text{safe}}(\tau)$ | Subtle clause/attribute axes stripped of high-variance boilerplate |
| **3. Regularization / RKHS** | L2 strength $\lambda = 1/(2Cn)$ | Fine $C$-grid in LR & BMA (`720`, `721`) | High-complexity linear distinctions beyond top-PC global trends |
| **4. Compositional / linguistic** | Char $n$-grams $\to$ tokens $\to$ sentences | `95` (char), `270` (MaxSim), BGE | Exact lexical/phrase triggers lost by document-level pooling |
| **5. Representational depth & width** | Layer index $\ell$, Matryoshka dims $d$ | `263` (layer 3 vs. 6), `mrl` | Surface/syntactic cues vs. abstract semantic gist |
| **6. Manifold / diffusion time** | Graph powers $S^m$ (hop count) | Label spreading (`234`) & Nyström resolvent | Intrinsic geodesic community structure vs. 1-hop chordal distance |
| **7. Temporal / memory plasticity** | Ageing half-life $H$, fast vs. slow weights | Streaming (`220`), hot-patching (`217`) | Sudden regime shifts / fresh incidents vs. stationary history |
| **8. Statistical / evidence** | Sample size $N$, Dirichlet backoff $\alpha$ | Learning curves (`2010`–`2073`), `a` | Data-supported local structure vs. prior / base model (`p_LR`) |
| **9. Environment / invariance** | Per-language / per-domain centering | Multilingual pooled+centred (`401`–`419`) | Task-invariant meaning stripped of language or source-domain shift |

---

## 37. Next-generation scale axes (2026 postdoc panel synthesis)

Extending the nine classical axes above, a modern 2026 ML lens (spanning frugal edge ML, diffusion/score matching, mechanistic interpretability, and test-time compute scaling) adds **five further scale axes** that plug directly into `contmus`:

| Next-gen scale axis | The knob | How it plugs into `contmus` |
| --- | --- | --- |
| **10. Test-time compute / escalation** | 0.05 ms $\to$ 5 ms $\to$ 500 ms per query | Route easy queries (high local mass, conformal set $= 1$) to `722` BMA, ambiguous ones to `508` multi-bank, and genuinely novel/OOD ones (low kernel mass) to a slow LLM verifier—then **write the verified answer back into memory (`217`)** so the 500 ms cost is paid only once per new region. |
| **11. Numeric precision / bit-width** | 1-bit sign $\to$ 4-bit PQ $\to$ `int8` $\to$ `fp16` | Exploit `0.17` stability across quantization (`minilm_fp16` +0.0015, `minilm_int8` +0.0145): use 1-bit Hamming distance (`POPCNT`) as an ultra-fast coarse/warm default over millions of rows and `fp16` exact cosine as the sharp top-$M$ foreground—paired with cross-lingual pivot banks (`419`) for low-resource languages. |
| **12. Diffusion / Tweedie denoising** | Noise level $\sigma = \sqrt{\tau / 2}$ | Compute zero-training Tweedie manifold projections $\hat{x}(\tau) = \sum_i w_i(x; \tau)\,x_i$ from the exact same kernel weights, and feed the **denoising residual** $r(x; \tau) = x - \hat{x}(\tau)$ (isolating non-boilerplate deviations like *Diversity*) as a new inductive bank. |
| **13. $L_0$ sparsity / concept resolution** | Active SAE concepts $k \in \{4, 16, 64, 256\}$ | Project frozen embeddings through a **Matryoshka Sparse Autoencoder** with faithfulness-checked concept labels: $k = 4$ gives human-readable defaults, $k = 64$ gives named exceptions, and `fine − coarse` contrast restores [DESIGN.md](DESIGN.md) / [RulesToCode.md](RulesToCode.md) explainability. |
| **14. Sequence frequency / SSM decay** | RoPE frequencies $\omega_j$ / SSM decays $\alpha_j$ | Extend `365` (multi-temperature attention) and `378` (MoE routing) to signed centre–surround contrast across geometric temporal-decay bands inside Transformers and Mamba/SSM layers. |

---

## 38. Physics-inspired scale axes & architectural concepts (theoretical physicists panel synthesis)

Viewing `contmus` through **Wilsonian Effective Field Theory (particle physics)**, **Supergravity & Kaluza–Klein compactification**, **Rotating Kerr Black Holes as Holographic Information Surfaces**, and the **Computational Universe (Kolmogorov/Levin depth)** contributes five further scale axes and concrete architectural designs:

| Physics concept / scale axis | What it explains in `contmus` | Concrete testable idea |
| --- | --- | --- |
| **15. Wilsonian RG & Running Couplings** *(Particle physics / EFT)* | Explains why all 9 local gates (`29`–`31`, `186`) and free metric learning (`81`) failed (non-renormalizable UV-divergent higher-dimension operators at $n = 750$) while $W x$ (relevant), $0.17\,d_1$ (marginal critical fixed point), and BMA survived. | Replace 16 free weights $c_j$ with a 2-parameter **RG beta function** $c(\tau)$ (smooth running coupling from UV asymptotic freedom to IR confinement) + enforce exact $U(1)$ softmax gauge invariance (class-centering readings before regularization). |
| **16. Kaluza–Klein Energy Scale & SUSY Cancellation** *(Supergravity)* | Explains why `278` and $(\Sigma + \tau I)^{-1}$ unlock hidden *Diversity* clauses (raising energy above the mass gap $1/R_{\text{KK}}$ excites compactified internal modes beneath macroscopic boilerplate) and why signed contrast works (boson–fermion vacuum-energy cancellation). | Pair **antithetic / mirrored banks** (e.g., task text vs. stripped template / null-prompt embedding) with opposite signs so shared nuisance vacuum energy cancels identically; enforce symmetry protection on any added field/gate so loop corrections cannot blow up validation. |
| **17. Holographic Horizon Area Law ($S \propto A$)** *(Black-hole information surfaces)* | In AdS/CFT, radial bulk depth $z$ *is* scale $\tau$, and Bekenstein–Hawking entropy scales with **horizon area**, not interior volume—explaining why uniform prototype compression (`221`) failed while 10% of queries carry 126% of gains (`analyses.md §288`). | **Horizon-only memory compression:** keep exact raw stored precedents *only* near the decision horizon (low LR margin / high local class entropy), and collapse confident cluster interiors into single macroscopic "charges" (centroids). |
| **18. Kerr Frame-Dragging (Asymmetric Similarity)** *(Rotating black holes)* | Symmetric cosine $x^\top y$ models a non-rotating Schwarzschild metric and cannot capture directed asymmetry (*ContractNLI* entailment, causal time flow in streaming `220`). | Add a **rank-2/4 skew-symmetric gauge term** $x^\top \Omega y$ ($\Omega^\top = -\Omega$) for directed / sentence-pair / temporal tasks so similarity breaks $x \leftrightarrow y$ symmetry cleanly. |
| **19. Algorithmic / Circuit-Depth Scale** *(Computational universe)* | Explains why *Diversity* (`state(A) != state(B) and amount > 75k`) defeats every smooth manifold kernel: tiny Kolmogorov complexity (~40 bits), infinite Riemannian curvature. | Add a **Depth-$k$ symbolic predicate bank** (short enumerated or LLM-proposed programs scored honestly by Levin complexity $L(\text{prog}) + \log_2(\text{steps})$ + prequential bits, returning directly to [DESIGN.md](DESIGN.md) / [RulesToCode.md](RulesToCode.md)) inside BMA alongside Depth-0 precedent lookup and Depth-1 linear $W x$—letting Bayes rule separate smooth manifolds from computable rules. |

---

# Part VII — Holistic Prioritization, Live Validation & Experiment-Generation Guide

*Lifts, deduplicates, and ranks all six perspectives (Parts I–VI) and all nineteen scale axes into one unified experimental agenda—anchored by the live Track D and multi-bank benchmark results of 2026-12-16.*

---

## 39. Live Experimental Validation (2026-12-16 Checkpoint)

Two major empirical milestones completed while this review was written directly validate the core diagnoses in Parts I–VI:

1. **Track D External Baselines & BMA Parity (all 200/200 complete, 0 failures):**
   Full-grid SSLR+LR BMA (`720`, `−0.0109` vs. ref) beats **every single-encoder external baseline tested**, both val-best and with matched full-grid BMA:
   - `327` / `3270` RBF SVM + Platt / BMA: `+0.0108 ± 0.0068` / `+0.0141 ± 0.0074` cSE vs. ref (`+0.0217` / `+0.0250` behind `720`; `34/99`, $p = 0.0024$).
   - `721` LR-BMA (21 $C$): `+0.0119` vs. ref (`+0.0228` behind `720`; `720` wins `151/198`, $p = 6.4\cdot 10^{-14}$).
   - `340` / `3400` Bagged LR (20× bootstrap) / BMA: `+0.0186 ± 0.0088` / `+0.0128 ± 0.0097` cSE (`+0.0295` / `+0.0237` behind `720`; `30/99`, $p = 0.00011$) — confirming SSLR's gain is local nonlinear structure, not variance reduction.
   - `325` / `3250` kNN–LR probability mixture / BMA: `+0.0226 ± 0.0098` / `+0.0172 ± 0.0100` cSE (`+0.0335` / `+0.0281` behind `720`) — confirming Amari's e-geodesic vs. m-geodesic thesis (§22).
   - `332` / `3320` MLP + dropout / BMA: `+0.1220` / `+0.1206` cSE; `321` / `3211` HistGBT / BMA: `+0.1569` / `+0.1313` cSE; `338` / `3380` diagonal Laplace Bayesian LR / BMA: `+0.1318` / `+0.1441` cSE.
2. **Multi-Bank Combination Ladder on BGE (validating Product-Manifold Heat Kernels §33 & simplex-constrained per-bank penalties):**
   - Naive concat-LR + shared `c`: `500` (`+0.0119`, 100/100) $\to$ `501` (`+0.0051`, 100/100) $\to$ `502` (`+0.0002`, 100/100).
   - Dropping concat-LR (`503`, own-LR, 100/100): **`−0.0163 ± 0.0114` cSE** (`66/99`, $p = 0.0012$) — an immediate `−0.0165` swing.
   - Adding simplex-constrained per-bank penalty (`504`, 100/100): **`−0.0186 ± 0.0114` cSE** (`67/99`, $p = 0.00056$; `Diversity −0.162` 5/5, `WikiChem −0.035` 15/15). *(Caught and fixed an unbounded $+M/-M$ inter-bank flat direction during `507` via `SUM_RATIO * relu(-s_b)²`.)*
   - Strictly inductive per-bank `507` (`93+95+270`, 64/100 BGE): **`−0.0194`** vs. ref (`MiniLM −0.0453` on 24/100 so far).
   - **Strictly inductive full-grid portfolio BMA (`508`, no `234`, 100/100 BGE):** **`−0.0265 ± 0.0143` cSE** (macro `−0.0354`, `61/99`, `−0.0148` ahead of `720`, `−0.0413` ahead of LR, winning 10/12 families including `Diversity −0.2665` 5/5).
   - **Full-grid portfolio BMA with `234` (`505`, 83/100 BGE):** **`−0.0313`** vs. ref (`−0.0168` ahead of `720`).

---

## 40. Six Convergent Bottlenecks & Unified Waves 0–4 Priority Ladder

Deduplicating all six parts collapses every proposal into **six convergent levers** executed across five ordered waves:

1. **Wave 0 (Live / Completing):** Track D parity (`325`–`3400`, `321`/`3211`, done) + multi-bank portfolios (`500`–`508`, running) + fresh splits `1–3` (`confirm_splits.py`).
2. **Wave 1A (Implemented & Queued in `proto/ideas_next.py`, `600`–`607`, strictly inductive Track A):**
   - `600` (exact Helmert hyperplane $c = \frac{1}{L}\mathbf{1} + Q\theta$ + convex Sobolev smoothness) & `605` (full-data `stored + val` exact thin-SVD Cholesky ALO full-grid BMA — targeting `−0.020` to `−0.035` vs. `0` with zero validation split).
   - `602` (nullspace-safe thin-SVD fractional $\Sigma$ + within-class $\Sigma_W$ whitening) & `606`/`607` (**scale-dependent whitening** $M_{\text{safe}}(\tau)$ with $\epsilon_j \propto (\tau_j/\tau^*)^2$ for total $\Sigma$ and within-class $\Sigma_W$, preserving $0.17\,d_1$ neighbor calibration).
   - `601` (zero-gate LR-backed hierarchical Dirichlet / continuous PPM), `603` (OOF $W$-subspace bank), and `604` (strictly inductive Nyström resolvent / multi-hop diffusion bank, Track A counterpart to `234`).
3. **Wave 1B (Next Zero-/Low-Param Mathematical Quick Wins, `608`–`614`):**
   - `608` **Coifman–Lafon $\alpha$-anisotropic normalization** ($\tilde{K}_\tau = K_\tau / q_\tau(x_i)^\alpha$, 2 lines, 0 params, cancels sampling-density hub drift, §28) + Sinkhorn bistochastic kernel.
   - `609` **Entropy-Matched ($N_{\text{eff}}$) Universal Scale-Space Ladder** ($H(w(x;\tau_j(x))) = \ln N_{\text{eff}, j}$, 0 params, triple invariance to scale + density + local $d_{\text{int}}(x)$, §23).
   - `610` **Pullback Fisher–Rao Metric Bank** ($d_{\text{pull}}^2 = (1-\beta)d_{\text{chord}}^2 + \beta\, d_{\text{FR}}^2(p_{\text{LR}}(x), p_{\text{LR}}^{\text{oof}}(x_i))$, §30).
   - `611` **Tweedie Denoising Residual Bank** ($r(x;\tau) = x - \sum_i w_i(x;\tau)x_i$, zero training, §37 #12).
   - `612` **Tempered $q$-Log Reading** ($\ln_q$, $q \in \{0.90, 0.95, 1.0\}$, §22) paired with label-noise stress testing.
   - `613` **Gromov $\delta$-hyperbolicity audit + Poincaré Hyperbolic Bank ($\mathbb{H}^d_c$)** (§31) & `614` **2-step discrete Forman/Ollivier–Ricci flow** (§32).
4. **Wave 2 (Champion Composition, DS Stress Suite & Fast Solvers, `615`–`631`):**
   - `615` Single-Encoder Track A Champion & `616` 80/20 Production Stack (`722`/`605` + Wave 1 winners + optional `95` char $n$-grams + `220` ageing).
   - `620`–`623` **Real-World DS Stress Suite:** 5/10/20% label-noise curves + `.audit_labels()`, group/contract & chronological splits, asymmetric-cost/PR-AUC/worst-slice KPIs, and **hybrid text + structured-tabular multi-bank** vs. LightGBM + embeddings.
   - `630` Dual row-space reduction ($n < d$) + Schur-complement Newton + exact Laplace Occam factor ($\gamma_{\text{eff}}$ replacing crude `½ log₂ n` MDL); `631` asymmetric Kerr skew-symmetric ($x^\top \Omega y$) & antithetic mirrored banks.
5. **Wave 3 (High-Ceiling LM & Large-$N$ Scaling Bets, `640`–`643`):**
   - `640` **Entropy-matched multi-temperature attention vs. Differential Attention** (`365` vs. `366` recall theorem + $4\times\text{–}16\times$ length extrapolation + RoPE/SSM decay contrast).
   - `641` Ageing multi-scale kNN-LM (`361`+`220`) on drifting long contexts; `642` scaled multi-temp MoE routing (`378`).
   - `643` Large-$N$ ($10^4\text{–}10^5$) hybrid ANN top-$M$ sharp + 64-prototype surround + horizon-only memory compression + 1-bit coarse / `fp16` sharp.
6. **Wave 4 (Reuniting with `DESIGN.md` & Production Packaging, `650`–`653`):**
   - `650` Online Switching-BMA / block-prequential SSLR over ageing horizons $H \in \{100, 500, 2000, \infty\}$ (minimax regime-shift regret, §26).
   - `651` Tropical Free-Energy hardening ($\Phi_k = -\tau \log p_k$, §24) + Depth-$k$ symbolic predicate bank scored by Levin complexity (§38 #19).
   - `652` Matryoshka SAE / named-concept "Explainability Tax" Pareto curve; `653` continuous-output soft LUTs (counted Gaussians + tangent-bundle local-linear smoothing, §33).
   - Drop-in `contmus.ScaleSpaceClassifier` (`sklearn` API + `.explain(top_k=5)` + `.add_examples()` + `.forget()` + `.audit_labels()` + `.preview_edit()` + encoder/drift guardrails + cold-start `2600` + two-axis abstention + test-time LLM escalation w/ write-back + density-weighted BMA active learning fixing `238`).

---

## 41. Six Experiment-Generation & Pre-Registration Rules

Every newly generated experiment should pass these six filters before implementation:

1. **No learned per-query or per-task gates on `c` at small $n$.** All 9 tested gates lost to validation overfitting. Use zero-parameter conjugate/geometric invariance (`601`, `608`, `609`) or exact $\tau = 1$ BMA instead.
2. **No blind memory pruning on clean benchmarks.** Uniform compression/editing (`221`, `223`, `224`) destroys boundary and rare-class precedents. Restrict reduction to horizon-only compression (`643`) or human-reviewed `.audit_labels()` validated under label noise (`620`).
3. **Nest `ref`/`LR` or combine via exact $\tau = 1$ BMA at $a = 0.003$.** Post-hoc validation tuning (`293`, `122`, LOO Safe-Bayes, MLE stacking) overfits; exact $\tau = 1$ BMA (`720`, `722`, `508`, `505`) eliminates selection regret and losing families at zero tuning cost.
4. **Enforce strict track, constraint & edge-case hygiene.** Separate Track A (inductive, same encoder), Track B (transductive), Track C (extra perception), and Track D (external baselines); keep multi-bank net sums on the simplex ($s_b \ge 0$ when $\sum c = 1$); guard `K = 1` (`SDSEyeProtection`) and $n < d$ nullspace directions.
5. **Preserve dimensionless physical scaling.** Normalize covariance spectra by $\bar{\lambda} = \operatorname{tr}(\Sigma)/d$ and re-align kernel temperatures to $0.17\,d_1^{(j)}$ (or exact $N_{\text{eff}}$ entropy matching) whenever distances are transformed.
6. **Pre-register hypothesis, family-clustered SE (`cSE`), and Go/Kill gate.** Evaluate every candidate via `proto/ideas_summary.py` against **both** `0` (SSLR ref) and `720` (full-grid BMA), reporting paired `cSE` and macro-family mean.

---

## 42. Quick Cross-Index: All 19 Scale Axes $\to$ Actionable Experiments

| Axes | Core knob(s) | Actionable roadmap IDs |
| --- | --- | --- |
| **1–3** *(Spatial, Spectral, Regularization)* | $\tau / N_{\text{eff}}$, $(\Sigma + \epsilon I)^{-1}$, $\lambda = 1/(2Cn)$ | `600`, `602`, `605`, `606`/`607`, `609`, `630` |
| **4–5** *(Compositional, Depth & Width)* | Char $\to$ MaxSim $\to$ doc; layer $\ell$, MRL dims | `508`, `616` (80/20 w/ `95`), `643` |
| **6, 12, 18** *(Manifold, Tweedie, Asymmetric)* | Graph hops $S^m$, $x - \hat{x}(\tau)$, skew $x^\top \Omega y$ | `604`, `608`, `610`, `611`, `613`, `614`, `631` |
| **7–9, 16** *(Temporal, Evidence, Invariance, Antithetic)* | Horizon $H$, Dirichlet $\alpha$, domain centering, mirror banks | `601`, `612`, `621`, `631`, `650` |
| **10–11, 17** *(Compute, Precision, Horizon Area)* | Escalation + write-back, 1-bit/`fp16`, horizon compression | `643`, `contmus` pkg |
| **13–15, 19** *(SAE Sparsity, RoPE/SSM, RG, Circuit Depth)* | Active concepts $k$, decay bands, smooth $c(\tau)$, Levin depth | `600`, `640`, `651`, `652`, `653` |

*(For the full standalone priority tables, dependency flowchart, Wave 1B selection dossiers `608`–`614`, failure-mode complementarity matrix, explicit deferral list, compute-budgeted schedules, and champion promotion protocol, see [research/experiment_roadmap.md](research/experiment_roadmap.md).)*
