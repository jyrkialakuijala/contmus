# contmus: design sketch

*contmus = Contrastive Multi-Scale Softmax. Data and parameter efficient prediction. The system described here was first called the formalizer.*

A system that, given a signal (1-D series, images, audio, multichannel sensor
data, tables, event streams…), **finds small, explicit programs that predict
it**, measures how good they are in bits, and emits them as code that a human
can review and a checker can verify.

The neural network (LLM or otherwise) is used only as an *untrusted proposer*.
Everything that is accepted passes through a small trusted kernel that scores
and checks it. The output is never "trust the weights"; it is a short program
plus a certificate.

---

## 1. The one objective: bits

Every candidate model `M` for data `x₁…xₙ` is scored by a two-part code length

```
L(M, x) = L(M)  +  Σₜ −log₂ p_M(xₜ | x<ₜ)
          ─────    ───────────────────────
          program  prequential (online) cost
          length
```

- **Prequential**: the model predicts `xₜ` using only `x<ₜ`, then updates. No
  train/test split, no leakage possible by construction, and overfitting is
  automatically paid for — a model with many free parameters predicts badly
  early on and the bits show it. This is exactly "data efficiency" as a number.
- **Program length** `L(M)` is the code length of the program's AST under a
  fixed prior over the DSL (§2). Adding a term must buy more bits than it costs.
- Bits are additive, so every component gets an exact **bit budget**:
  "this seasonal term saves 4.1 kbit over 10⁶ samples; it costs 38 bits to
  state". That is the core of reviewability.
- Bits give a generalization guarantee for free: by Occam / PAC-Bayes-style
  bounds, a model that compresses the data by *k* bits beyond the baseline is
  unlikely (≤ 2⁻ᵏ) to be doing so by chance.

Secondary objectives (kept as a Pareto front, not merged into one number):
compute per sample, memory/state size, latency, numeric precision.

## 2. The representation: a small typed DSL of predictors

Programs are ASTs in a deliberately small language, closer to the internals of
a context-modelling compressor than to a general programming language.

**Building blocks**

| Kind | Examples |
|---|---|
| Views / contexts | causal neighbourhoods (`x[t-1]`, `x[y-1][x+1]`, other channels at same position), scan orders, quantized/hashed context, bucketed derived features |
| Transforms | delta, lifting wavelets, linear prediction (fixed or adaptive LMS/RLS), colour/channel decorrelation, log/sqrt/Box-Cox, periodic folding |
| Estimators | adaptive counters / histograms per context, running mean/variance, parametric families (Laplace, logistic, Gaussian, mixtures, discretized), quantile models |
| Combiners | logistic mixing, gated selection by context, weighted product of experts, secondary estimation (APM/SSE) |
| Structure | piecewise / regime switching, change points, hierarchical sharing across channels |
| Dynamics | sparse ODE/difference-equation terms (SINDy-style libraries), state-space / Kalman blocks |

**Types carry the things we want to prove** (checked statically):

- *Shape and axes* — named dimensions (`time`, `row`, `col`, `channel`), so
  multidimensional signals are first-class, not flattened by accident.
- *Causality* — every view is indexed relative to the current position within
  a declared scan order; reading a not-yet-decoded sample is a type error.
  Leakage becomes impossible rather than merely tested for.
- *Units / dimensions* — adding metres to seconds does not type-check.
- *Numeric domain* — integer / fixed-point semantics by default, so the
  reference interpreter is bit-exact and reproducible on any machine.

## 2b. The backbone pattern: context model → per-context probability model

Most programs the formalizer produces should have one shape:

```
history x<ₜ ──▶ properties ──▶ context function ──▶ context c ──▶ model_c ──▶ p(xₜ | c)
               (features)     (decision tree,        (leaf id)    (per-leaf
                               quantizers, hash)                   distribution
                                                                   or predictor
                                                                   + residual)
```

- **Properties** are cheap, named, causal quantities: neighbour values,
  gradients, local variance, position/phase, other channels, earlier errors,
  or encoder features from §6b.
- **The context function** maps properties to a finite set of contexts,
  preferably as a **decision tree** (`if |grad| > 12 and channel == Y …`), as
  in the meta-adaptive context trees of JPEG XL; also quantize-and-combine or
  hashing when the tree would get too large.
- **Each leaf** holds a probability model for the outcome: an adaptive
  histogram, a parametric family (Laplace/logistic with a scale), or a
  *predictor plus a residual distribution*. Choosing which predictor to use is
  itself a per-leaf decision.

**Why this is the right default**

- *Readable.* A tree of conditions with a small distribution at each leaf is
  a table a statistician can review line by line. Each split carries its
  bit gain; each leaf carries its count and entropy.
- *MDL-native.* A split is accepted only if the bits it saves exceed the
  cost of stating it plus the learning cost of the new leaves (prequential
  scoring charges for that automatically). Tree growth, pruning and the
  stopping rule all follow from one criterion.
- *Data-efficient.* Leaves start from their parent's distribution
  (backoff/shrinkage, as in PPM, CTW or hierarchical Bayes) rather than from
  uniform, so a new context costs little until it has evidence. Similar
  leaves can be **clustered** to share one histogram (as in Brotli and
  JPEG XL context maps), which cuts parameters further.
- *Verifiable by enumeration.* The context function is total and has
  finitely many leaves, so many properties need no theorem prover: check
  every leaf. Monotonicity across an ordered property, bounds on predictions
  and normalization are finite checks. Bayesian averaging over all prunings
  (CTW) also gives an exact, provable regret bound against the best tree.
- *Works across data types.* Bits, symbols, integers, tokens, and quantized
  continuous values all use the same machinery. Multidimensional signals only
  change which properties are available.

**Extensions, in decreasing order of readability**

1. Per-leaf adaptation rates (stationary vs drifting contexts).
2. Secondary estimation (SSE/APM): a small second context model that
   corrects the first model's probabilities, for calibration.
3. Mixing several context models (logistic mixing, as in PAQ/cmix): strongest
   on raw bits, hardest to read. Allow it, but report how much each model
   contributes and how many bits the mix gains over the best single tree, so
   the cost in readability is explicit.

**Search implications.** Most of the search becomes: propose a property
(this is where the LLM helps: "try distance to the nearest edge", "try
day-of-week"), let a greedy MDL tree learner decide whether and where it
splits, then cluster and prune. Property proposals are cheap to test and
easy to explain.

## 2c. Differentiable context modeling: soft key–value contexts

The context function of §2b can also be learned by gradient descent, by
replacing hard leaves with **soft attention over a set of keys**:

```
q   = φ(x<ₜ)                         named properties (optionally scaled: q = D·φ)
wᵢ  = softmax_i( −d(q, kᵢ) / τ )     similarity to K learned keys
p(xₜ) = Σᵢ wᵢ · Pᵢ                   Pᵢ = the probability model attached to key i
```

**This is the same pattern as §2b, relaxed.** A key is a soft context, its
value is the leaf model, and the attention weights are a soft assignment
of the current history to contexts. Several familiar methods are special
cases or close relatives: Nadaraya–Watson kernel regression with a learned
metric (classical statistics, good for review), gated mixture of experts,
soft decision trees, prototype networks, and the context clustering in
context maps (keys ≈ cluster centroids).

**Design choices**

- *Interpolate distributions, not logits.* `Σ wᵢ Pᵢ` is a mixture: always
  normalized, and never worse than −log₂ wᵢ bits above any single
  component. Interpolating logits (`softmax(Σ wᵢ vᵢ)`) gives sharper
  predictions but weaker guarantees; allow it as an option.
- *Metric.* A diagonal (per-property) scale with an L1 penalty, so that each
  key depends on only a few named properties (automatic relevance
  determination). A full learned projection is stronger but harder to read.
- *Keys learned offline, values counted online.* Gradients shape the
  *structure* (keys, metric, τ); the values Pᵢ remain classical adaptive
  histograms updated with soft counts `nᵢ(x) += wᵢ`. The statistics stay
  readable and adaptive, and only the partition is learned.
- *Sparsity.* top-k, sparsemax or entmax instead of softmax, so only a few
  contexts are active at once. This makes the model easier to explain per
  prediction and cheaper to run.

**Annealing back to the verifiable form.** As τ → 0 the soft assignment
becomes nearest-key, i.e. a finite partition (Voronoi cells in property
space). This gives back the finite-leaf structure of §2b, so properties can be
checked by enumeration again. Workflow: train soft → anneal → harden →
report the hardening cost in bits ("hardening costs 0.4 %"). If the cost is
small, ship the hard model. Otherwise ship the soft one with weaker
certificates (interval bound propagation for bounds and monotonicity;
Lipschitz constants scale with 1/τ). A hardened Voronoi partition can also be
distilled into an axis-aligned tree for readability, again with its bit cost
reported.

**A readable variant: soft axis-aligned trees.** Sigmoid splits on single
properties (`σ((φⱼ − θ)/τ)`) anneal into an ordinary decision tree. Key–value
is better for interactions among many properties; soft trees stay readable
throughout. Both should be available, and bits decide between them.

**Keeping MDL honest under gradient training**

- Score with *block-prequential* evaluation: train on blocks 1…b, code
  block b+1, and repeat. The sum is still an honest code length.
- The cost of the parameters themselves can be made differentiable:
  variational / bits-back description length (a posterior over keys and
  metric; the KL to the prior is the parameter cost, as in "keeping neural
  networks simple"). Parameter precision then becomes part of the search:
  keys that only need 3 bits per coordinate are cheap.
- K (number of keys) is chosen by bits, not by hand: add keys while they
  pay, and merge keys whose values converge.

**Contrastive learning of the metric.** The goal of the context function is to
put histories with *similar futures* close together. A contrastive objective
states this directly:

- positives: pairs of histories followed by the same or similar outcomes;
  negatives: pairs whose outcomes differ. Use InfoNCE between the context
  embedding and the next outcome (or a short future), as in
  contrastive predictive coding, which maximizes a bound on the mutual
  information between context and future.
- This is a good *pre-training* signal for keys and metric, especially when
  outcomes are high-dimensional (multidimensional signals, tokens) and the
  likelihood is expensive. Selection and acceptance still go by bits: the
  contrastive loss is a proxy, the code length is the judge.
- Constraint: contrastive learning should act on a *metric over named
  properties*. Once it learns free-form embeddings of raw history, the
  context function becomes an unexplained network, which moves it to the
  untrusted side of the §6b boundary and tags it accordingly.

**When contrastive learning helps, and when it does not**

| Situation | Use | Reason |
|---|---|---|
| Small discrete outcome alphabet (bits, bytes, symbols) | likelihood (bits) directly | exact, cheap, already the objective; contrastive is only a worse proxy |
| High-dimensional or continuous outcome (patch, frame, sensor vector, token embedding) | contrastive for the metric/keys | no need to normalize over all outcomes; focuses on the predictable part and ignores noise |
| Lots of unlabeled data, few labels | contrastive pre-training | metric from abundant data, leaf statistics from scarce labels |
| Known nuisances (shift, lighting, gain) | contrastive with augmentations as positives | invariance becomes a stated, reviewable assumption |
| Fine distinctions between neighbouring contexts | NCE against the blurred model | the blur supplies hard, relevant negatives |
| Accepting a model, reporting performance | never contrastive | InfoNCE is capped at log N, biased, uncalibrated; bits are the judge |

**Two context models: a sharp one for information, a blurred one for contrast.**
Run the same key–value context model twice, with shared keys and values
but different temperatures:

```
p_info(x)     = Σ softmax(−d(q,k)/τ_low)  · P        sharp: specific to this context
p_contrast(x) = Σ softmax(−d(q,k)/τ_high) · P        blurred: what similar contexts generally do
```

The blurred model is a continuous version of the "parent context"
backoff in §2b (a local average in context space); the sharp model says what
is *specific* to this context. The comparison between them is useful in
four ways:

1. *Information map.* `log₂ p_info(x) / p_contrast(x)` per sample is the number of
   bits the specific context contributes beyond its neighbourhood. Summed per
   key, it shows which contexts carry real information; keys with ≈ 0 add
   nothing beyond the blur and can be merged or pruned. This makes a sharp
   MDL pruning criterion and a readable report.
2. *Contrastive training with a built-in negative distribution.* Train the
   sharp model on the density ratio against the blurred one (noise-contrastive
   estimation, with the blurred model as the noise distribution). The sharp
   model then spends its capacity only on what the blur cannot explain. NCE is
   most efficient when the noise distribution is close to the data, and a
   blurred version of the model is exactly that. This replaces ad-hoc
   negative sampling.
3. *Prediction by evidence-weighted combination.* For coding, combine the two
   with a weight that depends on evidence (soft counts in the active keys):
   early, or in rare contexts, trust the blur; later, trust the sharp model.
   This is backoff/shrinkage learned continuously, and it is a main source of
   data efficiency. Options: a linear mixture (safe bound), a geometric mixture
   `∝ p_info^(1+α) / p_contrast^α`, renormalized (amplifies what is
   distinctive, as in contrastive decoding; must be renormalized, and is only
   accepted if the bits say so), or a small SSE stage taking both
   probabilities plus a confidence value.
4. *Cheap.* Sharing keys and values means the contrast model costs one
   parameter (τ_high). It can also have its own coarser key set if the bits
   pay for it.

Generalization: a **temperature ladder** τ₁ < τ₂ < … < τ_m gives a multi-scale
decomposition in context space (like a Laplacian pyramid). Each level's
information beyond the next blurrier one is reported separately, and hierarchical
backoff becomes a mix over scales. As τ_low → 0 for hardening, the
sharp/blurred pair becomes the leaf/parent pair of the hard tree, so the
verifiable form is preserved.

**Local contrast: per-key temperatures and mix.** The amount of contrast and
the two temperatures can vary with locality. Store them at the same key
positions as the values: key i holds (τ_low,i, τ_high,i, mix_i), and the
query reads all three by the same lookup:

```
w_low,i  ∝ exp(−d_i/τ_low,i  − D/2·log τ_low,i)      Gaussian normalizer, so wide
w_high,i ∝ exp(−d_i/τ_high,i − D/2·log τ_high,i)     keys do not dominate everywhere
mix(x)   = Σ w_low,i · mix_i
log p    ∝ (1 + mix)·log p_low − mix·log p_high
```

The combination is done on log-probability vectors. In probability space the
same extrapolation can produce negative values. Each key's
parameters are deviations from global values under a prior, which is their
description-length cost. Prototype finding: per-key contrast needs data; it
loses below ~3k samples (3 extra parameters per key fitted from ~20 labels
over-fit leave-one-out) and gives the best result at 10k. The prior strength
should therefore be chosen by bits, not fixed.

**Explanations come for free.** Each key can be shown as its nearest real
histories ("this context = situations like these 5 examples"), its few
relevant properties, and its outcome histogram. Per prediction, the active
keys and their weights are the explanation.

## 3. Architecture

```
                ┌───────────────────────────────────────────┐
   data ───────▶│  Trusted kernel (small, audited)          │
                │  • DSL type checker                        │
                │  • reference interpreter (bit-exact)       │
                │  • prequential scorer  → bits / component  │
                │  • property checker (§5)                   │
                └───────────▲───────────────────┬───────────┘
                            │ candidate AST     │ scores, residual maps,
                            │                   │ failed obligations
                ┌───────────┴───────────────────▼───────────┐
                │  Untrusted search layer                    │
                │  • LLM proposer (hypotheses, edits)        │
                │  • enumerative / evolutionary search       │
                │  • sparse regression, symbolic regression  │
                │  • parameter fitting (gradient, EM, LS)    │
                └───────────────────┬───────────────────────┘
                                    ▼
                ┌───────────────────────────────────────────┐
                │  Outputs                                   │
                │  • the program (DSL + generated C/Rust/Py) │
                │  • bit-budget report & ablations           │
                │  • proof certificate / checked properties  │
                │  • residual analysis: what is unexplained  │
                └───────────────────────────────────────────┘
```

The split mirrors LCF-style provers: anyone may propose, only the kernel may
accept. The kernel should stay small enough for a person to read in an
afternoon.

## 4. The search loop

1. **Baselines first.** Order-0 histogram, previous-value, simple linear
   predictor. These anchor the bit scale and catch bugs.
2. **Look at where bits go.** The kernel produces a *surprise map*: −log₂ p per
   sample, aggregated by position, context, channel, time-of-day, etc. High,
   structured surprise is the signal for what to try next.
3. **Propose.** The LLM receives the current program, its bit budget, the
   surprise summaries, and metadata about the domain; it proposes *edits*
   (add a context, add a periodic term, split a regime, change the scan
   order, introduce a cross-channel predictor) with a one-line hypothesis.
   Cheap enumerative and sparse-regression searches run in parallel and do
   not need the LLM at all.
4. **Fit and score.** Parameters are fitted inside the prequential protocol (or
   fitted on a prefix and then frozen, with the prefix cost counted honestly).
5. **Accept only if bits go down** by more than the edit's program-length cost.
   Keep a Pareto front over (bits, compute, size).
6. **Simplify.** Periodically try deleting or merging components; anything that
   does not pay for itself is removed. This keeps programs readable.
7. **Stop** when proposals stop paying, or the residual passes whiteness /
   independence tests (nothing left to model with the current vocabulary).

The LLM's useful role is the *structural* leap — "this looks like a weekly
cycle modulated by temperature" — which is where enumerative search is weak.
Its errors are harmless: a wrong hypothesis just fails to save bits.

## 5. What "proven" means here — tiers of assurance

| Tier | Property | How |
|---|---|---|
| 0 | Well-typed, causal, unit-correct, shape-correct | DSL type checker |
| 1 | Every emitted distribution is normalized and gives every symbol p > 0 (finite code length always) | construction rules + static check |
| 2 | Numeric safety: no overflow, no division by zero, bounded state | abstract interpretation over fixed-point ranges; SMT for the residual cases |
| 3 | Domain properties: monotonicity, bounds, symmetry/equivariance, conservation laws, Lipschitz constants | stated as obligations in the DSL; discharged by SMT / interval arithmetic; hard ones exported to Lean |
| 4 | Generated C/Rust ≡ reference interpreter | translation validation, or the code generator itself verified; plus differential testing |
| 5 | Statistical claims: "compresses by k bits ⇒ generalizes", calibration | the bit accounting itself, + Occam/PAC-Bayes bound reported with the model |

Most practical value comes from tiers 0–2 and 5, which are cheap and fully
automatic. Tier 3 is where a user states what *must* hold ("predicted
concentration is never negative", "the model is invariant under 90° rotation")
and the system guarantees it.

## 6. Multidimensional signals

- A signal is a typed tensor with named axes plus a declared **scan order**
  (raster, Hilbert, multi-resolution/progressive, channel-interleaved). The
  scan order is itself a searchable choice and it determines which context
  is causal.
- Cross-axis structure (colour channels, sensor arrays, stereo audio) is
  modelled by conditioning later channels on earlier ones at the same
  position — searchable decorrelation, as in lossless image codecs.
- Multi-resolution (pyramid) views make long-range structure cheap to
  express in a small program.

## 6b. Learned front-ends: tokens and embeddings

For most real image (and audio, text) tasks, raw pixels are the wrong level
at which to write a short program. The practical split is:

```
 pixels ──▶ [ encoder: neural, frozen, untrusted ] ──▶ tokens / features ──▶ [ formal program ] ──▶ prediction
            perception                                   the trust boundary      statistics, pattern matching
```

**Bit accounting.** The encoder is a shared prior, like a dictionary that
ships with a decoder: it is trained on other data, paid for once across many
tasks, and *not* charged per dataset. It must be fixed before the data is
seen, or its cost must be charged. Then everything after the boundary is
scored as usual.

**Prefer discrete, interpretable features at the boundary**, in this order:

1. *Classical, fully specified extractors* (colour statistics, edges,
   wavelet energy, connected components, geometry): fully inside the formal
   world, but weak.
2. *Discrete tokens* (VQ codebooks, patch tokens): prequential bits are
   natural; tokens can be inspected by showing their nearest image patches.
3. *Sparse named concepts* (sparse-autoencoder features, concept detectors
   with labels such as "wheel", "text present"): the downstream program then
   reads like ordinary statistics: "p(defect) rises with `scratch` ∧
   `metal-surface`, unless `reflection`".
4. *Dense continuous embeddings*: usable (quantize, or fit a parametric
   density), but the downstream program becomes hard to read; avoid as the
   default.

The DSL treats each feature as a typed input with a provenance tag
(`classical`, `token`, `concept`, `dense`), so a reader can see at a glance
how much of a decision rests on unverified perception.

**What the certificate means across the boundary.** Proofs become
*conditional*: "given these feature values, the prediction is monotone in
X, normalized, bounded…". The encoder's behaviour is recorded as stated
*assumptions* with empirical evidence, not proof:

- stability of each used feature under declared nuisance transforms
  (crop, lighting, compression, noise), measured and reported;
- agreement between a concept's label and its activations on a held-out
  probe set;
- the per-feature bit budget shows how much the program depends on each
  assumption.

**Benefits beyond data efficiency.**

- *Shortcuts become visible.* If the small downstream program spends its
  bits on a `watermark` or `hospital-tag` feature, a reviewer sees it in
  one line, which a monolithic network would hide.
- *Progressive formalization.* Any used feature can be a target for the
  formalizer itself: try to find a small explicit program over pixels that
  reproduces it (e.g. a "brightness-in-upper-half" concept). When one is
  found and agrees within tolerance, the feature moves across the boundary
  from `concept` to `classical`, and the trusted part grows.

**Two modes of use.**

- *Discriminative* (predict a label or value from an image): the formal
  program is a sparse model over features: decision lists, small
  logistic models, context mixing on quantized features. Bits = cost of the
  labels given the features.
- *Generative* (predict the signal itself, e.g. next frame, missing region):
  a token-level spatial/sequence model in the DSL, with the encoder's decoder
  used only for visualization.

## 7. Outputs a reviewer actually reads

1. The program, typically tens of lines of DSL, with each component annotated
   by its bit saving and its cost.
2. Ablation table: remove each component and see what it was worth.
3. Surprise map / residual diagnostics: what remains unexplained.
4. Property certificate: which obligations were stated and how each was
   discharged (type system, SMT, Lean proof, test only).
5. Generated portable code with no dependencies, bit-exact with the reference.

## 8. Evaluation plan

- **Recovery on synthetic data**: generate data from known small programs
  (AR processes, periodic + regime switches, simple PDEs, textured images)
  and measure whether the formalizer recovers an equivalent program, and how
  many samples it needs. This tests data efficiency directly.
- **Real benchmarks**: standard time-series forecasting sets, lossless image
  and audio corpora (bits/sample is directly comparable to codecs), physical
  sensor logs.
- **Against neural baselines**: compare bits/sample at 10², 10³, 10⁴, 10⁵
  samples. The expected win is in the low-data regime and in auditability;
  at large n, neural models may win on raw bits, and the report should say so.

## 9. Milestones

1. **Kernel v0**: 1-D integer signals; properties → MDL context tree →
   per-leaf adaptive histograms / predictor+residual, with parent backoff and
   leaf clustering; prequential scorer; bit-budget report per split and leaf.
1b. **Soft contexts**: key–value and soft-tree context functions trained by
   gradient (block-prequential), annealing to hard partitions, with the
   hardening cost reported; contrastive pre-training of the metric. Head-to-head
   with the greedy MDL tree on the same data.
2. **Search v0**: enumerative search + greedy accept/simplify; synthetic
   recovery tests.
3. **LLM proposer**: edit protocol (structured JSON edits on the AST),
   surprise-map summaries as prompts.
4. **Multidimensional**: named axes, scan orders, cross-channel contexts;
   images.
4b. **Learned front-ends**: plug-in frozen encoders producing tokens /
   sparse concepts with provenance tags; discriminative mode over features;
   feature-stability reports in the certificate.
5. **Assurance**: range analysis and SMT obligations (tiers 1–3); code
   generator with differential tests (tier 4).
6. **Continuous-valued & dynamics**: discretized parametric families, SINDy
   libraries, state-space blocks.

## 10. Open questions

- **Continuous data**: what quantization step defines "bits" for real-valued
  signals? (Natural answer: the measurement precision, declared by the user.)
- **Prior over programs**: the DSL prior shapes what is found. Fixed and
  simple, or learned across tasks (with the risk that it stops being neutral)?
- **Point forecasts vs distributions**: many users want a number, not a
  distribution. The scorer needs distributions; the output can derive point
  forecasts (mean/median/quantile) from them.
- **Non-stationarity**: prequential adaptation handles slow drift; abrupt
  regime changes need explicit structure, or the bits will look bad.
- **How much of the kernel to verify formally** (e.g. in Lean) versus keeping
  it small and well-tested.
- **Implementation language**: Rust for the kernel (speed, bit-exactness), a
  Python front end for the search and LLM orchestration is one option.
