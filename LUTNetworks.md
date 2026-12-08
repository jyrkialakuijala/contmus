# Soft lookup tables: differentiable functions with deliberate sparsity

*Discussion. The key–value context model of
[ContrastiveSoftmax.md](ContrastiveSoftmax.md) is a lookup table with soft
addressing. This note covers what that means, what differentiating through
it buys, and how to compose many such tables into a network that stays
sparse on purpose and reviewable.*

---

## 1. A context model is a lookup table

A plain LUT computes an arbitrary function by addressing a table:

```
f(x) = T[ addr(x) ]          addr: quantize x to a cell; T: one stored value per cell
```

With fine enough cells, any function can be represented. That is the appeal
of a LUT, and its curse: a grid in D dimensions needs (cells per axis)^D
entries.

The key–value context model is the same thing with two changes:

```
f(x) = Σᵢ wᵢ(x) · Vᵢ          wᵢ(x) = softmax_i(−‖s ⊙ (x − kᵢ)‖² / τ)
```

1. **Cells are scattered, not on a grid.** Keys `kᵢ` sit where the data is,
   and the metric `s` shrinks irrelevant axes to nothing. The table covers the
   occupied, relevant part of the space, not the whole box.
2. **Addressing is soft.** The temperature τ is the interpolation kernel:

| τ | the read is | analogue |
|---|---|---|
| → 0 | nearest entry | plain LUT, Voronoi cells, nearest-neighbour |
| moderate | smooth blend of nearby entries | interpolated LUT (as in 3-D colour LUTs), RBF interpolation |
| large | average over a neighbourhood | blurred LUT, the "default" |

The **contrastive** read is then a familiar image-processing operation applied
to the table:

```
log p = (1+m)·log p_low − m·log p_high        (distributions, log domain)
v     = v_high + (1+m)·(v_low − v_high)        (vector values, linear domain)
```

This is **unsharp masking in the function's input space**: the blurred read is
the low-pass part, the sharp read adds back the detail, and m sets how much.
Per-key `m` is a locally adaptive sharpening filter. The vector form also shows
that **the blurred read is a skip path**: it is the default value, and the sharp
read is the residual added on top. The same structure as a residual
connection, with an explicit meaning.

A practical precedent: the secondary estimation stage (SSE/APM) in
context-mixing compressors is exactly a small 1-D interpolated LUT, indexed by
a context and by the (stretched) input probability. Its entries are updated
by gradient steps, and it sits *after* a mixer. Stacked, differentiable,
sparse LUTs already work in production entropy coders. The proposal here
generalizes that.

## 2. What differentiation over the structure gives

A hard LUT has a gradient only for its *contents*: the derivative of the
output with respect to a cell boundary is zero almost everywhere. Soft
addressing makes **every part of the structure differentiable**:

| with respect to | what it learns | form |
|---|---|---|
| values `Vᵢ` | the table contents | linear: ∂f/∂Vᵢ = wᵢ(x) |
| key positions `kᵢ` | *where* the cells are, i.e. where thresholds and borders lie | ∂wᵢ/∂kⱼ = wᵢ(δᵢⱼ − wⱼ)·∂(−dⱼ/τ)/∂kⱼ |
| metric `s` | which inputs matter (feature selection) | same chain rule |
| temperatures τ | how sharp each border is | ∂/∂τ of the softmax |
| contrast `m` | how much each region departs from its default | linear in the log/vector domain |
| the input `x` | sensitivity ∂f/∂x: chains to earlier stages, gives Lipschitz bounds and explanations | ∂f/∂x = Σ ∂wᵢ/∂x · Vᵢ |

Three properties make this especially suitable for learning *rules*:

1. **Gradients concentrate on borders.** The factor `wᵢ(1 − wᵢ)` is largest
   where two cells compete and near zero deep inside a cell. Training spends
   its signal on *where the threshold is* and leaves settled regions alone.
   That is what a rule writer's attention does too.
2. **Contents and addresses can be learned differently.** Values can be sufficient
   statistics (counts) updated in closed form, adaptive and auditable, while
   gradients move only the addresses. This is an EM-like split. Where a
   table has no direct target (inner layers, §3), its values are learned
   by gradient instead.
3. **Annealing is a continuation method.** Start with high τ (smooth, wide
   basins, every key gets gradient), then lower τ until the table is nearly
   hard. The end point is a discrete LUT, and its cost in bits relative to the soft
   version is measured.

**Lesson from the prototype:** gradient over addresses is powerful enough to
overfit. Learned key positions with too little data gamed the
leave-one-out objective and scored worse than the class prior. Every
differentiable degree of freedom of the structure needs a price in bits, or
the structure memorizes the labels.

## 2b. No separate activation function needed

The nonlinearity lives in the **addressing**: exponentials of distances,
normalized over keys. The read-out is linear in the values. That is enough:

- **Universality.** Normalized RBF networks / kernel smoothers are universal
  approximators. A table with enough keys represents any continuous function
  of its inputs. A fan-in-2 table is an arbitrary 2-D function, and circuits of
  arbitrary 2-input functions can compute anything, given enough width and depth.
- **ReLU is a special case.** Two keys on a line, one with value 0 and one with
  a linear value `v(x) = x`, read with softmax at temperature τ, give a smooth
  ReLU. It becomes exact as τ → 0. Max, min, thresholds, gating and
  if-then-else are all small tables.
- **Gating comes for free.** `Σ wᵢ(x)·Vᵢ` multiplies a data-dependent weight
  by a value: the multiplicative interaction ReLU networks have to approximate.

Three nuances matter for design:

1. **Constant values interpolate but never extrapolate.** With constant `Vᵢ`
   the output always lies in the convex hull of the values. For verification
   this is excellent (bounded, no blow-up through depth). For smooth trends it
   is wasteful: a straight line over a wide range needs many keys. Remedy:
   allow **affine values** `Vᵢ(x) = aᵢ + Bᵢ·(x − kᵢ)` (Takagi–Sugeno
   consequents, still no activation function). They give local linear models
   that extrapolate linearly. Bits decide per table whether the slope is worth
   its parameters. Bounds then come from interval arithmetic on the affine
   parts instead of the convex hull.
2. **Soft tables give a different kind of piecewise function.** At τ → 0, constant values
   give piecewise-*constant* functions over Voronoi cells, and affine values
   give piecewise-*linear* ones (the ReLU-network family). The temperature
   moves continuously between a smooth function and a crisp partition, which a
   fixed activation function cannot.
3. **Normalization stabilizes depth.** Every soft read is a convex combination,
   so activations cannot explode through a deep stack, and no layer norm is
   needed. The opposite failure mode remains: saturation as τ → 0, the
   analogue of dead ReLUs. The blurred read (the soft skip path) and
   annealing address it.

## 3. Composition: networks of small soft tables

One table in high dimension hits the curse of dimensionality. The way out is
the same one digital logic took: **compose many small tables.**

```
layer ℓ:   zᵢ^(ℓ+1) = LUT_i^(ℓ)( a few named variables from z^(ℓ) )
```

Each table reads 2–4 inputs and writes 1–2 named outputs. Precedents:

- **FPGAs** realize arbitrary logic as networks of 4–6-input LUTs.
- **Differentiable LUT and logic networks** (LUTNet, differentiable logic gate
  networks) train such networks by relaxing each gate or table.
- **Kolmogorov–Arnold representations / KANs** compose 1-D functions to build any
  continuous multivariate function.
- **Transformer feed-forward layers behave like key–value memories**, and
  product-key memory layers make large tables efficient. A stack of soft
  LUTs is a sparse, low-dimensional, named relative of that.

The difference from a neural network is not the mathematics but the **sparsity,
chosen deliberately and charged in bits**:

| sparsity | mechanism | buys |
|---|---|---|
| **input**: each table reads few variables | explicit fan-in of 2–4, or an L1 metric driving scales to 0 | avoids the curse of dimensionality; each table can be plotted |
| **address**: each read touches few entries | low τ, top-k, sparsemax/entmax | compute O(k) per table; an explanation is a handful of entries |
| **output**: each table writes few variables | small value vectors, named | intermediate variables with a meaning |
| **wiring**: few edges between tables | DAG structure search; an edge must save more bits than it costs | the network is a readable circuit diagram |
| **size**: few entries per table | add or merge keys only when bits say so | the description length stays small |

**Depth gives expressive power cheaply.** K entries per table and L layers can
carve up to on the order of K^L regions with only L·K entries, the same reason
deep piecewise-linear networks beat shallow ones. But every intermediate
variable is the output of a small table one can plot and name ("edge
strength", "seasonal phase", "risk tier"), and every decision has a **trace**:
the few entries read in each layer.

**Contrast in every layer.** Each table can be read sharp and blurred.
In vector form the blurred read is the default path and the sharp residual is
the detail, so a stack of contrastive tables is a residual network whose skip
connections mean "what this neighbourhood normally does". Per-key `m` decides,
layer by layer and region by region, how much detail passes.

## 3b. Butterfly wiring: general-purpose sparsity without wiring search

Choosing which tables connect to which (the wiring row in §3) is a hard
combinatorial search. A **butterfly** fixes the wiring in a way that is sparse
yet complete:

```
N variables, log₂N stages. In stage s, variables i and i ⊕ 2ˢ are paired and
passed through a small 2-input → 2-output soft table:

   (a, b) ──▶ LUT_{s,i}(a, b) ──▶ (a', b')

Example, N = 8:
   stage 0 pairs: (0,1) (2,3) (4,5) (6,7)
   stage 1 pairs: (0,2) (1,3) (4,6) (5,7)
   stage 2 pairs: (0,4) (1,5) (2,6) (3,7)
   → 12 small tables; every output depends on all 8 inputs.
```

- **Complete mixing at N·log N cost.** After log₂N stages every output depends
  on every input, using N/2 · log₂N small tables. A dense layer needs N² weights;
  a butterfly needs O(N log N). This is the FFT's structure, and Hadamard,
  wavelet and sorting networks share it.
- **Generalizes fast linear transforms.** With linear 2×2 nodes a butterfly can
  represent the FFT, DCT, Hadamard and wavelet transforms exactly, and learned
  butterfly / Monarch factorizations recover them from data. With *soft-LUT* nodes,
  each node is a learned nonlinear 2-D function. The result is a nonlinear
  transform with FFT-like cost and connectivity.
- **Wiring becomes a fixed, regular schedule.** There is no structure search.
  Sparsity is then chosen *within* the schedule: a node that learns
  (near-)identity, or whose info bits are ≈ 0, is removed (it is a wire).
  The surviving nodes are the computation. Bits decide which nodes exist.
- **Any routing is reachable.** A Beneš network (two butterflies back to back,
  2·log₂N − 1 stages of 2×2 switches) can realize *any* permutation of its
  inputs. With soft switch nodes that anneal to hard ones, "which variable
  should meet which" becomes differentiable, and in the limit it is exact routing.
  This also fixes the butterfly's built-in bias: put a learned permutation in
  front when the variables have no natural order (tabular data). Keep the plain
  dyadic order where it matches the data's structure (signals, images,
  multi-resolution).
- **Reversible, lossless variant.** Write each node in *lifting* form:
  `a' = a + P(b)`, `b' = b + U(a')`, with P and U soft LUTs. Each node is
  then exactly invertible, even in integer arithmetic, and so is the whole
  butterfly. This is a learned nonlinear integer wavelet, the
  structure lossless image codecs already use with fixed predictors. For the
  formalizer it means: transform with a reversible LUT-butterfly, then code the
  outputs with the contrastive context model. Bits stay exact, nothing is lost,
  and the transform is a circuit of 2-D tables one can plot.
- **Per-sample sparsity on top.** With low τ, each node reads one or two of its
  entries, so evaluation can skip work, and the trace of a decision is a
  path of log₂N small lookups per output.

Trade-offs: fan-in 2 means depth log₂N, which is long for gradients when N is
large. Radix-4 nodes (4 inputs, 4-D tables) halve the depth at the cost of
bigger tables, and bits can choose the radix per stage. The dyadic pairing is an
assumption about the data. Where it is wrong, the learned permutation (Beneš
front end) has to pay for itself in bits.

## 3c. Width expansion: lift up 4–8×, compute sparse, project down

Running the butterfly on N wires is the minimum. Lifting the N inputs to
rN wires (r ≈ 4–8), running the butterfly at that width and contracting at the
end often makes the computation *easier*, not just bigger:

```
x (N) ──▶ lift: N → rN ──▶ butterfly of soft LUTs at width rN ──▶ contract: rN → outputs
          (per-input 1-D tables,     (log₂(rN) stages,                (sparse readout /
           pair tables, or a          sparse activation)               context model over
           random projection)                                          the expanded features)
```

**Why projecting up helps**

- *Separability.* Problems that are tangled in N dimensions become simple
  (often linear or axis-aligned) in more dimensions (Cover's theorem; the
  kernel trick; random features). After lifting, each small table can solve
  an easy local problem instead of a hard one.
- *Linear dynamics in a lifted space.* Nonlinear systems become (nearly) linear
  when observed through enough lifted functions (Koopman / extended DMD). For
  prediction of signals, the lifted wires can carry a near-linear state.
- *Room to compute.* Expansion gives scratch wires: a stage can keep the old
  value, a nonlinear feature of it, and a combination with its partner all at
  once, without adding depth. It is the same reason transformer feed-forward
  layers expand 4×.
- *Fixed wiring is less restrictive.* In a width-N butterfly each variable meets
  a fixed set of partners. With r copies, made differently, each input meets
  r times as many partner combinations, so the fixed schedule loses most of its
  bias.
- *Readability, not only accuracy.* In a narrow layer, many concepts must
  share wires (superposition), so no wire means one thing. An expanded,
  *sparsely active* layer lets each wire carry a single concept, which is why
  sparse autoencoders expand to find interpretable features. For the formalizer,
  expansion is a readability tool: more wires, each with one meaning, few
  active at a time.
- *Invertibility.* Reversible (lifting-form) butterflies need extra room to
  express hard transforms. Padding with extra channels (augmented flows) keeps
  exact invertibility while adding capacity.

**How to lift, in LUT terms**

- *Per-input 1-D tables*: each scalar input becomes r soft-bin activations
  (a soft one-hot or thermometer code). This is binarization as in
  CABAC-style entropy coders: a value turned into several simple decisions, each
  with its own context. It is also the KAN-style basis expansion.
- *Pair tables with more outputs*: the first butterfly stage emits r outputs
  per pair instead of 2, i.e. r different 2-D functions of the same two inputs.
- *Random or learned linear projection*: cheap and generic, but the lifted
  wires then have no names. Prefer the table-based lifts when readability matters.

**A soft LUT is already an expand–contract.** Inside, a table with K keys maps
its input to K softmax weights (up to K dimensions, sparse) and then to its
values (back down). So the question is not whether to expand inside the tables;
they already do. It is how *wide the wires between tables* should be.
Wide wires with sparse activation give the network its working memory.

**Sparsity keeps it cheap**

- Compute is rN·log₂(rN) node evaluations: r = 8 costs about 8× the plain
  butterfly plus 3 stages, still far below a dense (rN)² layer.
- Activation sparsity (low τ, top-k across the expanded wires) means most wires
  are inactive for a given sample. Per-sample compute and the decision trace
  stay small.
- Bits decide the width: a lifted wire that never carries information beyond its
  default (info bits ≈ 0) is removed. The useful r may differ per input and per
  stage.

**Caution from the prototype.** Every expanded wire adds parameters fitted from
the same data. Per-key parameters overfit at small n (ContrastiveSoftmax.md
§6), and expansion multiplies that risk. Expansion pays off with enough data
or with a real description-length charge per wire, and should grow with n
rather than being fixed at 8×.

## 4. Why this is verifiable

After annealing (τ → 0) every table is a finite map, so the network is a
**finite circuit**:

- each layer has finitely many output values, so the network has finitely many
  paths. Properties can be checked by enumerating reachable cells layer by
  layer, or handed to SAT/SMT, since the circuit is a logic circuit over small
  finite domains;
- where some tables stay soft, interval arithmetic propagates bounds through
  them exactly, because each soft table is a convex combination of its entries:
  **the output always lies within the range of the entries it can read.**
  This is a free, sound bound;
- ∂f/∂x is available in closed form, so Lipschitz constants and monotonicity can
  be checked per table and composed;
- the emitted code is a list of small tables plus a ~20-line evaluator,
  bit-exact in fixed point.

Compare a neural network, where none of these come cheap: activations
are unbounded, there are no named intermediates, and the regions are
combinatorial and unlabelled.

## 5. Training a stack: issues and known remedies

| issue | remedy |
|---|---|
| inner tables have no direct target, so counts cannot be used there | inner values by gradient; counts in the last (outcome) table; or target propagation / EM per layer |
| dead entries: keys that never win get no gradient | anneal from high τ; re-seed dead keys at high-loss points (as VQ codebook restarts and k-means splitting do) |
| vanishing gradients as τ → 0 | anneal slowly; straight-through estimator at the end; keep the blurred skip path soft |
| overfitting of addresses (seen in the prototype) | bits for every structural parameter; block-prequential scoring; grow fan-in, keys and edges only when they pay |
| wiring search is combinatorial | start from a dense soft wiring with an L1/gating penalty, prune to sparse; or let the LLM propose named intermediate variables and wire them |
| intermediate variables lose meaning during training | anchor some to named properties; report each table's input/output plot and the info bits it adds |

## 6. Where this sits

```
 crisp code / decision trees ── hard LUT networks ── soft sparse LUT networks ── dense neural networks
  readable, brittle,              circuits             trainable, sparse,        trainable, opaque,
  no gradient                                          readable, hardenable      not hardenable
```

The claim is that the middle-right position is reachable by training and keeps
most of the left side's virtues: an arbitrary function, learned by
gradient, held in small tables with named inputs and outputs, sparse by
design, with each piece paid for in bits and the whole collapsible to a
finite, checkable circuit.

## 7. Next experiment

A two-layer sparse soft-LUT network on the prototype's 5-class problem:

- layer 1: tables of fan-in 2 over the 8 inputs, each writing one variable;
- layer 2: the existing contrastive context model reading the layer-1
  variables, with counts as values.

Measure against the single-layer model and the MLP: bits per label versus n,
number of entries, hardening cost, and whether the layer-1 variables align
with the informative dimensions and ignore the noise dimensions.
