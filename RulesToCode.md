# From complex rules to code: contrastive softmax as a fuzzy rule system

*Discussion. Why the sharp/blurred context model of
[ContrastiveSoftmax.md](ContrastiveSoftmax.md) could be a key piece in turning
complex decision rules, or the behaviour of opaque models, into reviewable code
and non-neural fuzzy decision systems.*

---

## 1. The problem

Most real decision procedures are neither crisp logic nor pure statistics:

- **Written rules with defaults and exceptions**: tax and benefit rules,
  clinical guidelines, credit policy, safety standards, the heuristics inside a
  codec. "Normally X; but if A and B, then Y; unless C."
- **Fuzzy borders**: "high fever", "large deviation", "almost the same colour".
  The rule is clear in the middle and uncertain at the edge.
- **Uneven evidence**: some situations occur thousands of times, others a
  handful. The rule should be confident in the first and cautious in the second.

The two usual tools each get one half right:

| | crisp code / decision trees | neural networks |
|---|---|---|
| reviewable, verifiable | yes | no |
| handles fuzzy borders | badly: thresholds are brittle | well |
| defaults + exceptions | by hand, and they pile up | implicitly, invisibly |
| says how sure it is, and why | no | not in an auditable way |
| needs little data | if a person writes it | no |

What we want: something **trained like a neural model** whose **trained form is a
small rule base**, with fuzzy borders where the data is fuzzy, crisp ones where it
is crisp, and an explicit account of evidence and exceptions.

## 2. The contrastive softmax *is* a fuzzy rule base

Read the model of ContrastiveSoftmax.md as a classical fuzzy system
(Takagi–Sugeno / Mamdani style). The correspondence is almost one-to-one:

| model element | fuzzy-rule reading |
|---|---|
| key `kᵢ` (a prototype in named properties) | the rule's antecedent: "situations like this" |
| metric scale `s_d` | which variables the rules depend on; near 0 = irrelevant (the prototype learned this for the noise dimensions) |
| low temperature `τ_low,i` | membership width: how sharp the rule's border is |
| softmax over keys | fuzzy AND/OR across competing rules (normalized firing strengths) |
| counts `Pᵢ(y)` with evidence `Nᵢ` | the consequent, **with its support**: how often this rule has been seen, and with what outcomes |
| blurred reading `τ_high` | the **default**: what the neighbourhood of this rule generally implies |
| mix `mᵢ` | the **exception strength**: how much this rule overrides its default (m > 0), or defers to it (m < 0) |
| info bits `log₂ p_low/p_high` | how much the rule says beyond its default; the rule's value |

The last three rows are the part classical fuzzy systems lack. A fuzzy rule base
usually has no principled notion of a *default* or an *exception*, so
exceptions get bolted on and interact unpredictably. Here default reasoning in
the sense of non-monotonic logic is built in: every rule is read against its own
blurred neighbourhood, and how far it may depart from that default is a number
learned from evidence.

**Prior art, to be clear.** Differentiable fuzzy systems (ANFIS: Jang 1993,
Takagi–Sugeno rules whose Gaussian memberships are trained by gradient and
whose linear consequents are fitted by least squares; usually a grid
partition, so rule count grows exponentially with inputs), RBF networks,
Nadaraya–Watson kernel regression, prototype networks and mixtures of experts all
share the "soft prototypes" core. The additions here are:

1. *counted* consequents (auditable statistics with support, adaptive online)
   instead of trained weights;
2. the *sharp-vs-blurred contrast* as an explicit default/exception mechanism,
   with locality-dependent strength;
3. *bits* as the single currency for whether a rule, an exception or a parameter
   earns its place;
4. a *hardening path* to crisp, exhaustively checkable code, with its cost measured.

## 3. Evidence from the prototype

The prototype (`proto/`, synthetic 5-class problem with heavy overlap) already
shows some of the behaviours a rule system needs. Later experiments
(ContrastiveSoftmax.md §5b–5c) weakened several of these points; the caveats
are included here:

- **The model fits when to trust a rule.** The global contrast learned
  `m ≈ −3.0 + 0.9·log(1 + evidence)`: back off to the default below about 20
  supporting examples, assert the specific rule above. The form of that gate
  was given; only its two coefficients were learned, and a constant mix did
  about as well in one of two runs.
- **Most regions are defaults; a few are exceptions.** With per-key contrast at
  n=10 000, most keys have m < 0 (defer to the neighbourhood) and a minority have
  m > 0 (genuine exceptions). The rule base sorts itself into "general rules" and
  "special cases".
- **It drops irrelevant variables.** Learned metric scales are 1.7–3.2 on the
  informative dimensions and 0.02–0.5 on the noise dimensions. The rule
  antecedents mention only the variables that matter.
- **Crisp versus fuzzy is measurable.** The cost of hardening (sharp reading
  becomes nearest-key) is reported in bits: 0.04–0.13 bits/label for the single
  softmax. For the shared-blur model it was ≈0 at n=10 000 with 64 keys but
  0.16 with 150 keys, and for per-key models it is large (≈0.5), so hardening
  is measurable but not yet reliable. The number answers "how
  much of this decision procedure can be written as plain if/else?"
- **Exceptions are not free.** With too little data the per-key model adds
  exceptions the data cannot support, and fails badly (ContrastiveSoftmax.md §6).
  For a rule system this is the right lesson: an exception must be paid for in
  evidence. The fix, charging each exception a description length, is the
  same rule a good legal or clinical editor applies ("don't add a special case
  for one anecdote").
- **Data efficiency.** From about 100 to 10 000 samples the key–value models
  beat a small neural network on bits per label, needing about 3× less data
  for the same quality. Most of that comes from the stored or clustered samples
  with a learned metric and one temperature; the contrast adds at most a few
  hundredths of a bit. Below about 50 samples nothing beats class frequencies.

## 4. A pipeline from data or from an opaque model to code

```
 data, or a teacher model ──▶ fit contrastive softmax ──▶ prune / merge keys ──▶ harden where cheap ──▶ emit code + certificate
   (labels or soft labels)     (structure by gradient,     (info bits ≈ 0,          (crisp regions →         (if/else + small fuzzy
                               counts by counting)          redundant defaults)      if/else; fuzzy          table; bits, support,
                                                                                     regions stay soft)      verified properties)
```

1. **Fit.** From labelled data, or by **distilling a teacher**: a neural
   network, a gradient-boosted model, an LLM applying a written policy, or a
   legacy rule engine. With a teacher, fit to its soft outputs and report
   *fidelity in bits*: the KL divergence between teacher and rule base is
   exactly the number of bits of the teacher's behaviour the readable model fails
   to capture. That puts a number on the explainability gap, where today
   it is a feeling.
2. **Prune and merge.** Keys whose info bits ≈ 0 add nothing beyond their
   default: remove them. Keys with converging consequents: merge them. Every
   change is accepted only if total bits do not get worse by more than it saves in
   description length.
3. **Harden selectively.** For each region, compare the soft and the
   nearest-key version. Where hardening costs ≈ 0 bits, emit crisp code. Where it
   costs a lot, the border is genuinely fuzzy: keep a small kernel table there.
   The output is *mostly crisp code with a measured fuzzy remainder*.
4. **Emit code.** A list of prototypes in named variables, their consequents
   with counts, temperatures and exception strengths, plus a ~20-line evaluator
   in fixed-point arithmetic. It is deterministic, has no dependencies, and is
   bit-exact with the reference.
5. **Certify.**
   - crisp regions: exhaustive enumeration (finitely many leaves);
   - fuzzy regions: interval bounds on outputs, monotonicity checks;
   - every rule: its support (count), its value (info bits), its exception
     strength;
   - globally: bits per decision versus the teacher or the data, and the
     hardening cost.

**The reverse direction matters just as much: written rules into the model.**
An existing policy can be encoded as initial keys: prototypes from its
conditions, consequents as *prior counts* weighted by how much one trusts the
document. Data then updates the counts. Where data and policy disagree, the
difference shows up as concrete, located evidence: "this rule's consequent moved
from 90 % approve to 60 % on 1 400 cases". That diff is something a policy owner
can act on.

## 4b. Embeddings inside a rule system: precedent tables

The same structure works when keys and values are **embeddings**: of a text,
a case, an image, a situation. A rule is then a stored pair:

```
key   = embedding of an exemplar situation       ("a claim like this one")
value = the outcome: a distribution over named outcomes, a few named scalars,
        or an output embedding                   ("was decided like this")
source = the original exemplar and its explanation, kept with the pair
```

A query is answered by soft attention over these pairs: **reasoning by
precedent**, close to how case law works. Several things become possible that
are hard in a neural model:

- **Predictable interpolation.** The output is a convex combination of stored
  values with known weights. It cannot invent an outcome outside what is
  stored. For each decision one can list the few pairs that carried the
  weight and how much each one did.
- **Human-observable pairs.** A key vector cannot be read directly, but its
  pair can be shown through its source exemplar, its nearest real cases and
  its outcome counts. Keys should stay **anchored to real exemplars** (start
  them at real cases, and penalize drift away, or snap them back to the
  nearest real case as prototype networks do), so every key always has
  something concrete to show.
- **Explanations with measured fidelity.** An LLM can write a summary of what a
  key's cases have in common ("water damage, older building, no prior
  claims"). That summary is untrusted, but it can be *tested*: have the
  explanation alone predict which cases the key attracts, and measure the
  agreement in bits. Explanations that do not predict their key's weights are
  rejected. So explanations become checked claims rather than stories.
- **Local, previewable edits.** Adding, removing or correcting a pair changes
  decisions only where that key gets weight, and the temperature bounds how
  far that reaches. Before deploying an edit, replay past cases and list
  exactly which decisions would change. This is model editing with a known
  blast radius.
- **Defaults and exceptions, again.** The blurred read is what the
  neighbourhood of precedents generally decides; the sharp read is the
  closest precedents; m says how special this region is. An explanation can
  say "decided like A and B, which depart from the general pattern because …".

**Design rules for doing this safely**

1. **Do not interpolate raw output embeddings and decode the midpoint.** The
   midpoint of two embeddings need not decode to anything meaningful. Keep
   outputs as distributions over named outcomes or as named scalars, where
   interpolation has a clear meaning. If outputs must be embeddings, decode
   to the nearest *stored* value and report the weights.
2. **Generic embedding similarity is not decision similarity.** Cosine
   similarity in a general-purpose embedding reflects topic and style as much
   as substance. Learn the metric. For dense embeddings a diagonal metric
   means nothing, because the dimensions have no names. Use a learned low-rank
   projection, or better, first project the embedding onto **named concept
   directions** (concept detectors, sparse-autoencoder features, LLM-scored
   attributes; see DESIGN.md §6b) and learn the metric over those.
3. **High-dimensional distances concentrate.** In raw high-dimensional
   embeddings all distances look alike and the softmax goes flat. Projecting
   to a few named concepts fixes this as well.
4. **Pin the encoder.** Keys are only meaningful for the encoder version that
   made them. A new encoder means re-embedding the exemplars and re-checking
   decisions.
5. **Similarity can be gamed.** An input crafted to land near a favourable
   key gets that key's outcome. Bound the influence of any single key, and
   watch for queries that sit unusually close to keys.
6. **Exemplars are data.** Keys anchored to real cases store real cases. That
   needs the same privacy handling as the case records themselves.

## 5. Why this matters for an LLM-based formalizer

LLMs are good at *proposing* rules and properties and bad at being *trusted*
with their exact application. In this architecture:

- the LLM proposes **named properties** ("debt-to-income ratio", "distance to
  the nearest edge") and candidate rules or exceptions;
- the contrastive softmax decides from data whether, where and how strongly
  each one applies, and charges each one bits;
- the result is code plus a certificate, which a person or a checker can
  review without trusting the LLM.

So the neural component stays where it is strong (perception, proposing
hypotheses, reading documents), and the decision itself becomes an auditable
artifact with explicit evidence, defaults and exceptions.

## 6. Limits and risks

- **Garbage in.** Prototypes live in the space of named properties. If the right
  property is missing, no amount of keys will express the rule compactly. The
  property-proposal step is the crux.
- **High-order interactions.** Rules involving many variables at once need many
  keys, or a learned projection that is harder to read. Decision trees can still
  be better there; bits should choose.
- **"Fuzzy" can hide hedging.** A soft region is less verifiable than a crisp
  one. Always report the hardening cost, so softness is a measured property of
  the data and not an escape from commitment.
- **Exceptions need evidence.** Per-key parameters overfit badly at small n. The
  description-length charge is not optional.
- **Distribution shift.** Counts adapt online, which helps, but a rule base
  fitted to yesterday's population encodes yesterday's defaults. Support counts
  and timestamps per rule make that visible, but it does not fix itself.
- **Fidelity is not correctness.** Distilling a biased teacher gives a readable
  biased rule base. That is still an improvement, because the bias becomes
  inspectable, but it must not be mistaken for validation.

## 7. Experiments that would test the claim

1. **Rule recovery.** Generate data from a known rule system with defaults,
   exceptions and fuzzy thresholds (e.g. a synthetic credit or triage policy).
   Measure whether the fitted model recovers the rules, their exceptions and
   their border widths, and how many samples it needs.
2. **Distillation fidelity versus size.** Distil an MLP / gradient-boosted
   teacher on tabular benchmarks. Plot fidelity in bits against the number of
   rules, and compare with decision-tree and rule-list extraction at equal size.
3. **Policy plus data.** Start from a written policy as prior counts, add
   data, and check that the reported diffs point to the places where the
   policy is actually wrong.
4. **Crisp fraction.** For each benchmark, report the share of decisions made
   in regions where hardening is free. This estimates how much of a "complex
   rule" is really code and how much is genuinely fuzzy.
5. **Code emission.** Generate fixed-point C/Rust from a fitted model and verify
   it bit-exactly against the reference, with exhaustive checks of the crisp
   regions.
