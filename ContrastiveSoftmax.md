# Contrastive softmax: sharp vs blurred context models

*Part of contmus (Contrastive Multi-Scale Softmax).*

A context model reads the current situation by soft attention over a set of
keys, and each key holds a small probability model (counts). The
*contrastive softmax* reads the **same model twice**, at a low and a high
temperature, and predicts with what the sharp reading knows *beyond* the
blurred one. The amount of contrast and both temperatures can depend on
where in context space the query lands.

Prototype: `proto/` (`models.py`, `run.py`, `data.py`). Broader design:
`DESIGN.md` §2b–2c.

---

## 1. The model

Inputs are named, causal properties `x` (D dims). K keys `kᵢ`, a learned
diagonal metric `s`, and per-key class counts.

```
dᵢ(x)      = ‖ s ⊙ (x − kᵢ) ‖²

reading at temperature τ:
wᵢ(x; τ)   ∝ exp(−dᵢ/τ)                                 softmax over keys
p(y | x; τ) = Σᵢ wᵢ(x; τ) · Pᵢ(y)

values (counted, not learned by gradient):
nᵢ(y)      = Σ_training points j   wᵢ(xⱼ; τ_low) · [yⱼ = y]
Pᵢ(y)      = (nᵢ(y) + a·π(y)) / (Nᵢ + a)                Dirichlet backoff to the class prior π
```

**Contrastive combination** (on log-probability vectors, then renormalized):

```
log p(y|x) ∝ (1 + m(x)) · log p_low(y|x)  −  m(x) · log p_high(y|x)
```

- `m > 0`: amplify what is specific to this context compared with its
  neighbourhood (sharpen).
- `m < 0`: back off toward the neighbourhood (shrinkage).
- `m = 0`: the plain single-temperature model.

Doing this in probability space instead, `(1+m)·p_low − m·p_high`, can give
negative probabilities. Log space with renormalization is always valid.

### Variants

| name | blurred reading | contrast amount m |
|---|---|---|
| single softmax (`kv-soft`) | none | 0 |
| blur with own counts (`kv-contrast`) | separate counts accumulated with τ_high | global: `m = α₀ + α₁·log(1+evidence)` |
| **blur = same model** (`kv-shared`) | same counts as the sharp reading; only the read-out temperature differs | global, as above |
| **per-key lookup** (`kv-local`) | same counts; per-key τ_high,i | per key: `m(x) = Σᵢ wᵢ(x;τ_low,i)·mᵢ + α₁·log(1+evidence)` |

`evidence(x) = Σᵢ wᵢ(x)·Nᵢ`, the soft count of training data behind the
current prediction.

### Per-key lookup

Every key carries `(τ_low,i, τ_high,i, mᵢ)` **at the same key position** as
its counts. One lookup reads values, temperatures and mix together:

```
w_low,i  ∝ exp(−dᵢ/τ_low,i  − D/2 · log τ_low,i)
w_high,i ∝ exp(−dᵢ/τ_high,i − D/2 · log τ_high,i)
```

The `−D/2·log τ` term is the Gaussian kernel normalizer. Without it, a key
with a large temperature gets a large weight *everywhere* and drowns out the
sharp keys. With it, the weights are the responsibilities of a Gaussian
mixture with per-component widths. Each per-key parameter is a deviation from
a global value under a Gaussian prior (width σ), which acts as its
description-length cost.

## 2. Why it should help

1. **Learned backoff.** The blurred reading is a continuous version of
   "back off to the parent context". Mixing by evidence lets rare contexts
   lean on their neighbourhood and frequent ones stand on their own. (The
   prototype does not show this to be the main source of the gain: see the
   ingredient analysis in §5c.)
2. **Information map.** `log₂ p_low(y)/p_high(y)` per sample is the number of
   bits the specific context contributes beyond its neighbourhood. Summed per
   key, it shows which contexts carry information. Keys near 0 can be pruned
   or merged.
3. **Contrastive training without picking negatives.** The blurred reading is
   a natural noise distribution for noise-contrastive estimation: it supplies
   plausible alternatives rather than random ones, so the sharp model learns
   exactly the distinctions the blur misses. In this prototype the outcome is
   a small class alphabet, so training uses the exact code length
   (leave-one-out bits). The NCE form matters for multidimensional outcomes.
4. **Cheap.** The shared variant adds 3 global parameters (τ_high, α₀, α₁).
5. **Hardening.** As τ_low → 0 the sharp reading becomes nearest-key: a
   finite set of contexts that can be verified exhaustively. The
   sharp/blurred pair then becomes a leaf/parent pair.

## 3. Training

- **Structure by gradient, statistics by counting.** Gradients train only the
  metric `s`, the temperatures, `m`/`α`, and the Dirichlet strength `a`. Keys
  are placed by k-means in the learned metric and re-placed every round (3
  rounds × 200 Adam steps). Counts are never gradient parameters.
- **Objective = leave-one-out code length.** Each training label is coded with
  counts that exclude its own contribution. This is computed in closed form,
  without materializing a (N, K, C) tensor:
  `pₙ(c) = Σₖ Aₙₖ (nₖ(c) + a·π_c) − [c=yₙ]·Σₖ Aₙₖ·wₙₖ`, with
  `Aₙₖ = w^q_nk / (Nₖ − wₙₖ + a)`.
- **Large n.** Above 20 000 samples, each step uses a random 20 000-point
  subset, with counts (and the removed self-count) scaled up to n.
- **Learning the keys by gradient fails.** With K·D free key coordinates, the
  LOO objective is gamed: keys carve out cells containing only same-class
  points. An earlier version scored *worse than the class prior* on test data
  that way.

## 4. Test problem

Five classes, 4 informative + 4 pure-noise dimensions. Each class is a
mixture of Gaussian (full covariance), Student-t (df=3) and rotated Laplace
components, mostly drawn from a **shared** bank, so classes overlap heavily.
Priors are unequal and 5 % of labels are random. The generator is known, so
the **Bayes floor** H(Y|X) is computed exactly, and results are given as
bits/label above it. Test set: 20 000 samples.

## 5. Results

Excess bits/label above the Bayes floor (1.577), mean of 3 runs, keys capped
at 64:

| model | n=100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| class prior only | 0.660 | 0.647 | 0.631 | 0.629 | 0.628 |
| hard k-means contexts | 0.864 | 0.704 | 0.560 | 0.442 | 0.395 |
| neural net (2×64 ReLU, early stopping) | 0.599 | 0.531 | 0.334 | 0.194 | 0.105 |
| single softmax | **0.581** | 0.326 | 0.210 | 0.141 | 0.117 |
| blur with own counts | 0.781 | 0.357 | 0.180 | 0.118 | 0.097 |
| blur = same model | 0.817 | **0.326** | **0.172** | **0.117** | 0.111 |
| per-key lookup (σ=1, no kernel normalizer)¹ | 3.222 | 0.632 | 0.234 | 0.118 | **0.081** |

¹ This row predates the Gaussian kernel normalizer. With it, a single run at
n=1 000 improves from 0.379 to 0.219.

Hardened forms (nearest key for the sharp reading), same table:

| model | 100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| single softmax, hard | 1.068 | 0.459 | 0.340 | 0.210 | 0.156 |
| blur = same model, hard | 0.964 | 0.454 | 0.572 | 0.424 | 0.112 |
| per-key lookup, hard | 7.44 | 9.48 | 0.730 | 0.530 | 0.393 |

What the models learned:

- **Global contrast fits an evidence gate.** For example
  `m ≈ −3.0 + 0.9·log(1+evidence)`: back off below about 20 counts, sharpen
  above. The functional form `α₀ + α₁·log(1+evidence)` was given to the model;
  only the two coefficients were learned, and at n=100 they came out with the
  opposite sign.
- **Per-key values spread widely.** At n=10 000, across keys (10th–90th
  percentile): τ_low 0.45–2.97, τ_high 1.9–12.5, m from −1.27 to +0.43. Most
  keys back off and a minority sharpen, so the amount of contrast really is
  local.
- **The metric is readable.** At n=10 000 the per-dimension scale is 1.7–3.2
  on informative dimensions and 0.02–0.5 on noise dimensions.

### Scaling to more samples

Excess bits/label, mean of 2 runs, keys capped at 64
(`proto/results/results_scale_k64.txt`). All kv models here include the Gaussian
kernel normalizer.

| model | n=3 000 | 10 000 | 30 000 | 100 000 |
|---|---|---|---|---|
| neural net (2×64) | 0.185 | 0.101 | **0.047** | **0.029** |
| single softmax | 0.145 | 0.118 | 0.101 | 0.100 |
| blur = same model | 0.119 | 0.107 | 0.101 | 0.092 |
| per-key lookup | **0.109** | **0.083** | 0.059 | 0.062 |
| single softmax, hard | 0.218 | 0.157 | 0.131 | 0.131 |
| blur = same model, hard | 0.438 | 0.108 | 0.101 | 0.092 |
| per-key lookup, hard | 0.619 | 0.307 | 0.656 | 0.126 |

- **With 64 keys the kv models plateau** at about 0.06–0.10 bits above the
  floor, and **the neural net overtakes them from 30 000 samples**: at 100 000
  it is twice as close to the floor as the best kv model. The data-efficiency
  advantage holds for roughly 300–10 000 samples, not at scale.
- Per-key contrast stays the best kv variant at every size from 3 000 up, but
  it does not improve from 30 000 to 100 000: the limit is capacity (keys),
  not data.
- The gain of the same-model blur over the single softmax shrinks to
  ≤ 0.01 bits from 10 000 on.

**With up to 256 keys** (`results/results_scale_k256.txt`; K = 82, 150, 256, 256;
mean of 2 runs):

| model | n=3 000 | 10 000 | 30 000 | 100 000 |
|---|---|---|---|---|
| neural net (2×64), from above | 0.185 | 0.101 | 0.047 | 0.029 |
| blur = same model | **0.108** | 0.083 | 0.057 | 0.060 |
| per-key lookup | 0.128 | **0.064** | **0.038** | **0.028** |
| blur = same model, hard | 0.446 | 0.247 | 0.290 | 0.060 |
| per-key lookup, hard | 0.640 | 0.435 | 0.516 | 0.514 |

- **More keys lift the plateau.** The 64-key limit, not the method, caused it.
  With 256 keys the per-key model is ahead of the neural net at 10 000 and
  30 000 samples and level with it at 100 000 (0.028 vs 0.029).
- The same-model blur with global temperatures still plateaus near 0.06:
  at this scale the per-key temperatures and mix are what use the extra data.
- At 3 000 samples more keys make the per-key model worse (0.128 vs 0.109
  with 64 keys): fewer points per key, more over-fitting.
- The number of keys should grow with the data, and be chosen by bits.
- The hardened per-key model remains unusable (≈ 0.5).
- Hardening the same-model blur is not reliably free either: 0.247 hard vs
  0.083 soft at 10 000 samples with 150 keys, although it was free with 64.

Known flaw in the per-key rows above: when keys are re-placed by k-means
between rounds, the per-key temperatures and mix stayed attached to the old
key index (`reset_local=False`, the default in `fit_kv`). With the reset, single
runs changed by −0.010 to +0.003 bits at 3 000 and by −0.006 at 10 000, so the
per-key numbers are at most slightly pessimistic.

## 5b. One key–value pair per training sample

`proto/pointwise.py`: all training samples are copied in as keys, their labels
are the values, and a training sample never reads its own key. The only
trained parameters are the per-dimension metric (8), one backoff strength and
the temperature parameters. Excess bits/label, mean of 2 runs
(`results/results_pointwise.txt`):

| model | n=300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|
| neural net (from §5) | 0.531 | 0.334 | 0.19 | 0.10 |
| 64 clustered keys, blur = same model (from §5) | 0.326 | 0.172 | 0.117 | 0.111 |
| **stored samples, metric + one temperature** | **0.263** | 0.173 | 0.118 | **0.079** |
| stored samples, 16-level ladder, positive weights | 0.263 | 0.173 | 0.119 | 0.080 |
| stored samples, 16-level ladder, signed weights | 0.459 | 0.207 | 0.124 | 0.085 |
| stored samples, ladder, signed, penalty λ=1 on negative weights | 0.278 | 0.176 | 0.122 | 0.096 |

- Storing the samples with ten trained parameters is the best or equal-best
  model up to 10 000 samples, except for the 150-key per-key model at 10 000
  (0.064). The cost is at prediction time: every query reads all samples.
- **The 16-level temperature ladder (levels √2 apart, linear mix) adds
  nothing** in any form, with stored samples or with clustered keys
  (`results/results_ladder.txt` was stopped early; single runs at n=1 000 gave 0.19–0.24
  for shared weights and 0.21–1.59 for per-key weights, against 0.18 for the
  two-temperature model). Positive weights collapse to one level; signed
  weights oscillate between neighbouring levels unless penalized.
- **Metric matters more than temperature.** With the metric fixed, learning
  the 16 weights gains 0.02 bits at n=1 000 (0.343 vs 0.362); learning the
  metric with one temperature gives 0.172.

## 5c. What the further experiments showed

All on the stored-sample model unless noted. Files are in `proto/`.

- **Which ingredient of the two-temperature model matters** (64 clustered keys,
  n=3 000, 2 runs, `results/results_analyze3000.txt`): geometric + evidence 0.119 / 0.119;
  geometric, constant mix 0.134 / 0.117; linear + evidence 0.127 / 0.123;
  linear, constant mix 0.137 / 0.139; single softmax 0.143–0.147. Only the
  linear constant mix is clearly worse; the others cannot be separated.
- **Per-sample temperatures** (one per stored sample) over-fit without
  regularization (0.41 vs 0.17 at n=1 000). A penalty pulling each temperature
  towards the softmax-weighted average of the others removes that, and at 600
  training steps gives 0.003–0.007 bits over one shared temperature in four of
  four runs (`results/results_smooth.txt`). Using the model's own temperatures for the
  regularizer's weights works equally well (`results/results_selftemp.txt`).
- **That gain is an early-stopping effect.** Trained for 10 000 steps with
  300–400 samples, every per-sample variant ends worse than one shared
  temperature, at every regularization strength tried; training bits keep
  falling while test bits rise (`results/results_long300.txt`, `results/results_long400.txt`).
- **Very small data** (2–100 samples, 10 training sets each,
  `results/results_tiny.txt`, `results/results_nn_tiny.txt`): below about 50 samples nothing
  beats class frequencies. Neural nets are far worse there (8–46 bits above
  the floor at 2 samples). The 9-parameter metric over-fits below 100 samples.
- **Best single temperature vs number of samples** (`results/results_trace_temp.txt`,
  `results/results_temp_grid_*.txt`): with the metric trained at each fixed
  temperature (and normalized so it cannot absorb it), the best temperature on
  the test set falls from 22.6 at 30 samples to 4 at 100, 1.4 at 300, 0.7 at
  1 000 and 0.5 at 3 000. Lowest training loss picks the same temperature only
  from about 1 000 samples; below 100 it picks far too narrow a one. Cosine
  annealing of the learning rate changes results by ≤ 0.006 bits.
- **Fixed contrast +1.25 / −0.25** (two readings, weights not trained,
  `results/results_contrast_*.txt`), best setting on the test set against the best
  single temperature: +0.001 bits at 100 samples (5 sets), +0.005 at 300
  (5 sets), +0.002 at 1 000 (2 sets), −0.001 at 3 000 (1 set). The high
  temperature must be close to the low one (2× is best; 4× and 16× are
  clearly worse). −0.5 is worse at every size.

Caution for 5b–5c: several of these numbers are the best setting *chosen on
the test set*, and prior width, penalty strength and step count were also
picked after looking at test results. Differences of a few thousandths of a
bit are within that selection effect and within run-to-run variation.

## 5d. Selection on validation data, and a problem with varying density

`proto/varscale.py`, results in `proto/results/results_varscale_*.txt`. Two
changes against 5b–5c:

- **The temperature is chosen on held-out training data.** A quarter of each
  training set is held out; the model stores and trains on the rest, and the
  temperature with the fewest validation bits is used. The test set only
  reports.
- **A second problem, "varscale".** Every mixture component's width is
  multiplied by its own factor, log-uniform in 0.15–2.5, so tight dense
  clusters sit next to broad sparse ones (Bayes floor 1.274 bits/label).

Stored-sample model, normalized metric, 300 steps with cosine annealing, 12
temperatures from 0.25 to 11.3. Excess bits/label, temperature chosen on
validation; 6, 4 and 2 training sets at n = 300, 1 000 and 3 000:

| problem | model | n=300 | 1 000 | 3 000 |
|---|---|---|---|---|
| standard | one temperature | 0.365 | 0.185 | 0.122 |
| standard | fixed contrast +1.25 / −0.25, ratio 2 | 0.391 | 0.186 | 0.120 |
| standard | per-sample temperature, smoothness λ=100 | 0.357 | 0.180 | 0.119 |
| varscale | one temperature | 0.403 | 0.251 | 0.177 |
| varscale | fixed contrast +1.25 / −0.25, ratio 2 | 0.436 | 0.258 | 0.186 |
| varscale | per-sample temperature, smoothness λ=100 | 0.403 | 0.252 | 0.177 |

Paired difference to one temperature on the same training sets (mean ±
standard error; negative is better):

| problem | model | n=300 | 1 000 | 3 000 |
|---|---|---|---|---|
| standard | fixed contrast | +0.026 ± 0.015 | +0.001 ± 0.002 | −0.002 ± 0.000 |
| standard | per-sample temperature | −0.008 ± 0.003 | −0.005 ± 0.001 | −0.003 ± 0.001 |
| varscale | fixed contrast | +0.033 ± 0.015 | +0.007 ± 0.002 | +0.009 ± 0.000 |
| varscale | per-sample temperature | +0.001 ± 0.006 | +0.002 ± 0.003 | +0.000 ± 0.002 |

- **Varying density does not make the fixed contrast useful.** It is worse
  than one temperature at every size on varscale, and on the standard problem
  it is worse at 300 and level from 1 000. At 300 samples most of the loss
  comes from two or three training sets (+0.04 to +0.09 bits each); whether
  that is the clamping of negative probabilities was not checked.
- **Per-sample temperatures gain 0.003–0.008 bits on the standard problem**
  (better on 11 of 12 training sets) **and nothing on varscale**, the problem
  built to need them. These are 300-step runs, so the early-stopping caveat
  of 5c applies.
- **Choosing the temperature on validation data costs about 0.04 bits at 300
  samples** on the standard problem (0.365 against 0.328 for the best
  temperature on the test set) and nothing measurable from 1 000. With 75
  validation points the chosen temperature ranges from 0.25 to 4.
- The absolute numbers are not comparable with 5b: a quarter of the samples
  is not stored, and the training sets are different draws.
- The n=3 000 column has two training sets; its standard errors are not
  reliable.

## 5e. Banking77: text intents on frozen sentence embeddings

`proto/banking77.py` (embeddings from `proto/banking77_embed.py`), results in
`proto/results/results_banking77_*.txt`. Banking77 has 77 intents, 10 003
training and 3 080 test queries. Queries are embedded by a frozen sentence
encoder (all-MiniLM-L6-v2, 384 dims; bge-base-en-v1.5, 768 dims); the
stored-sample model reads squared distances between unit-length embeddings.
A quarter of the training data is held out to choose the temperature (and
the regularization of the baseline); models store and train on the rest.
Two regimes: 10 queries per intent (578 stored, 5 draws) and the full
training set (7 503 stored, 2 splits). There is no Bayes floor here, so the
table gives test bits/label and accuracy.

| model | MiniLM, 10 per class | MiniLM, full | BGE, 10 per class | BGE, full |
|---|---|---|---|---|
| logistic regression on the embeddings | 0.950, 82.1 % | 0.417, 92.0 % | 0.749, 85.8 % | 0.347, 93.4 % |
| soft nearest neighbours, nothing trained | 2.050, 80.4 % | 0.961, 91.2 % | 1.902, 85.1 % | 0.891, 93.0 % |
| one temperature, backoff strength trained | 1.213, 80.6 % | 0.529, 91.8 % | 0.939, 85.5 % | 0.447, 93.5 % |
| one temperature, metric trained | 1.110, 79.9 % | 0.474, 91.5 % ¹ | 1.007, 84.0 % | 0.434, 93.2 % |
| linear contrast +1.25 / −0.25 (ratio 2) | 1.224, 79.9 % | 0.528, 91.4 % | 0.924, 84.2 % | 0.411, 93.1 % |
| log-space contrast +1.25 / −0.25 | 1.129, 79.7 % | 0.460, 91.8 % ¹ | 0.933, 84.3 % | 0.400, 93.2 % |
| log-space mix +0.75 / +0.25 (back off) | 1.146, 79.6 % | 0.520, 91.6 % | 1.045, 83.4 % | 0.461, 93.1 % |
| log-space, weights over (τ, 2τ) learned | 1.135, 79.5 % | 0.464, 91.9 % | **0.871**, 84.3 % | **0.372**, 93.4 % |
| per-sample temperature, smoothness λ=100 | 1.285, 75.9 % | 0.470, 91.1 % | 1.013, 81.0 % | 0.473, 91.4 % |

¹ From a second grid extended down to τ = 0.0006
(`results_banking77_minilm_full_lowtau.txt`). On the first grid (from 0.005)
the single temperature sat at the lower edge and scored 0.487, which made
the contrast look better than it is (−0.027 instead of −0.014).

Paired difference to "one temperature, metric trained" (bits; negative is
better; mean ± standard error over draws):

| model | MiniLM, 10 per class | MiniLM, full | BGE, 10 per class | BGE, full |
|---|---|---|---|---|
| log-space contrast +1.25 / −0.25 | +0.019 ± 0.009 | −0.014 ± 0.001 | −0.074 ± 0.006 | −0.034 ± 0.000 |
| log-space, learned weights | +0.025 ± 0.005 | −0.010 ² | −0.136 ± 0.005 | −0.062 ± 0.001 |
| linear contrast +1.25 / −0.25 | +0.114 ± 0.002 | +0.054 ² | −0.083 ± 0.009 | −0.023 ± 0.003 |

² Difference of means taken from two different grids.

- **This is the first setting where the contrast clearly helps.** On BGE
  embeddings the learned log-space contrast is better than one temperature
  on every draw, by 0.14 bits with 10 queries per intent and by 0.06 bits on
  the full set. It is also better than the best model without a trained
  metric (0.871 against 0.939, and 0.372 against 0.447).
- **The learned weights are a sharpening contrast.** They come out at about
  (+1.6, −0.6) with 10 per class and (+1.5, −0.5) on the full set, on both
  encoders: more contrast than the fixed +1.25 / −0.25. A back-off mix with
  positive weights is worse than one temperature everywhere.
- **On MiniLM the gain is small or absent**: −0.014 bits on the full set and
  +0.02 with 10 per class. There the trained metric absorbs the temperature
  (the best single temperature is at or below 0.001), which it does not do
  on BGE.
- **Log space is the safer form.** The linear contrast fails outright (above
  6 bits) at low temperatures on both encoders, from clamped negative
  probabilities; where it does work (BGE) it is close to the log-space form.
  The log-space contrast also fails below a temperature of about 0.0013 on
  MiniLM, where training does not get started.
- **Logistic regression is still ahead in bits** in all four settings: by
  0.12 and 0.025 bits against the learned contrast on BGE. Accuracy on the
  full set is level (93.4 % both).
- **The trained metric over-fits with few samples in 768 dimensions.** With
  10 per class on BGE, training only the backoff strength (0.939) beats
  training the 768-parameter metric (1.007).
- **Per-sample temperatures do not help** here in any setting.

Not done: contrast without a trained metric, more than two temperatures,
contrast amounts beyond the learned (τ, 2τ) pair, and other ratios. The full
set has two validation splits of one training set, so its standard errors
describe the split and the optimizer, not a new sample.

### 16-level ladder on Banking77 (BGE)

`banking77.py --ladder 0.0566`, results in
`results_banking77_bge_*_ladder.txt`. Sixteen temperatures from 0.005 to
0.905 (√2 apart) are read at once and mixed with a 16-valued weight vector
whose entries sum to 1; the weights start with everything on τ = 0.057 and
are trained with the metric (600 steps). Test bits/label; difference to one
temperature with a trained metric in brackets:

| model | 10 per class (5 draws) | full (2 splits) |
|---|---|---|
| logistic regression | 0.749 | 0.347 |
| one temperature, metric trained | 1.007 | 0.434 |
| two temperatures (τ, 2τ), log-space, learned | 0.871 (−0.136 ± 0.005) | 0.372 (−0.062 ± 0.001) |
| 16 levels, signed, linear | 1.053 (+0.046 ± 0.030) | 0.417 (−0.017 ± 0.004) |
| 16 levels, signed, log-space | 1.036 (+0.029 ± 0.042) | **0.350** (−0.084 ± 0.001) |
| 16 levels, signed, log-space, penalty λ=1 on negative weights | **0.871** (−0.136 ± 0.016) | **0.349** (−0.085 ± 0.001) |
| 16 levels, positive, linear | 0.940 (−0.067 ± 0.005) | 0.438 (+0.004 ± 0.000) |
| 16 levels, positive, log-space | 0.929 (−0.078 ± 0.007) | 0.418 (−0.016 ± 0.000) |

- **On the full set the signed log-space ladder reaches logistic regression**
  (0.350 against 0.347 bits, 93.3 % against 93.4 %), and is 0.022 bits better
  than the two-temperature contrast. This is the first result here in which
  more than two scales help.
- **Signed weights are what matter.** Positive weights collapse onto one
  level (0.89–0.96 of the weight) and gain at most 0.016 bits on the full
  set. That also bounds what the longer training (600 against 300 steps)
  explains.
- **The learned shape is centre–surround.** Without a penalty: positive
  weights around τ = 0.03–0.11 (peak about +1.3 at 0.057) and negative
  weights on the wide levels from 0.23 up (−0.2 to −0.5). With the penalty
  the surround is flattened to about −0.04 per level and the result is the
  same on the full set.
- **Log space is needed.** The same signed ladder mixed linearly gains only
  0.017 bits on the full set.
- **With 10 queries per intent the unpenalized signed ladder over-fits**
  (worse than one temperature on 3 of 5 draws, with a large spread). With the
  penalty it equals the two-temperature contrast.
- With few samples the positive ladders are better than the single
  temperature by 0.07–0.08 bits although they collapse onto one level; the
  cause was not separated (longer training, a fixed start temperature
  instead of one chosen on validation, or the small remaining mix).

Caution: the start temperature 0.057 was taken from the earlier Banking77
runs, including their test-set tables, and the ladder was not tuned further.

**The same ladders on MiniLM** (`results_banking77_minilm_*_ladder_b*.txt`),
started on τ = 0.057 or on τ = 0.01. Test bits/label; difference to one
temperature with a trained metric from the same runs in brackets (that
reference is 1.110 and 0.487; on the extended grid it is 0.474 on the full
set):

| model | 10 per class, start 0.057 | 10 per class, start 0.01 | full, start 0.057 | full, start 0.01 |
|---|---|---|---|---|
| logistic regression | 0.950 | 0.950 | 0.417 | 0.417 |
| two temperatures, log-space, learned | 1.135 (+0.025) | 1.135 (+0.025) | 0.464 (−0.023) | 0.464 (−0.023) |
| 16 levels, signed, linear | 1.317 (+0.208) | 1.275 (+0.165) | 0.502 (+0.015) | 0.500 (+0.013) |
| 16 levels, signed, log-space | 1.174 (+0.064) | 1.216 (+0.106) | **0.422** (−0.065) | 0.436 (−0.051) |
| 16 levels, signed, log-space, λ=1 | 1.142 (+0.032) | 1.119 (+0.009) | 0.436 (−0.051) | 0.464 (−0.024) |
| 16 levels, positive, log-space | 1.149 (+0.039) | 1.142 (+0.033) | 0.482 (−0.005) | 0.476 (−0.011) |

- **On the full set the signed log-space ladder comes within 0.005 bits of
  logistic regression** (0.422 against 0.417), 0.05 bits better than the
  best single temperature on the extended grid and 0.04 better than the
  two-temperature contrast. Same pattern as BGE.
- **With 10 queries per intent every ladder is worse than one temperature**
  on MiniLM; the penalty on negative weights reduces the loss to +0.01–0.03.
- **The learned weights stay peaked at the start level.** Started at 0.01,
  the largest weight is at 0.01 (+0.76); started at 0.057, it is at 0.057
  (+1.33). The weights train at a tenth of the metric's learning rate, so
  the start temperature is effectively a hyperparameter, and the two starts
  differ by 0.014 bits on the full set. It should be chosen on validation
  data or the weights given a faster learning rate.
- The shape is again centre–surround in log space: positive from the peak
  up to about 0.2, negative on the widest levels (about −0.3 to −0.6).


## 5f. NLU++: multi-label intents, banking and hotels

`nlupp.py`, results in `results_nlupp_{banking,hotels}_{mid,large}.txt`.
NLU++ comes from the same PolyAI collection as Banking77. Each utterance has
zero or more of 48 (banking, 2071 utterances) or 40 (hotels, 1009
utterances) intents. Each intent is treated as its own yes/no outcome,
predicted from the stored samples' labels with a Dirichlet backoff to the
intent's frequency. Signed mixing in log space adds the log-odds. The
encoder is BGE, embeddings are frozen, and the data is in 20 folds:

- **mid** trains on 2 folds (about 210 utterances in banking, 95 in hotels,
  of which a quarter is held out) and tests on the other 18, over 10 runs.
- **large** trains on 18 folds and tests on 2, over 5 runs.

A quarter of each training set is held out to choose the temperature, the
ladder start level (0.007–0.226) and the LR C. Scores are test bits per
utterance, summed over intents, with micro-F1 at a threshold of 0.5. The
difference to one temperature with a trained metric is in brackets.

| model | banking mid | banking large | hotels mid | hotels large |
|---|---|---|---|---|
| logistic regression | **5.59** (59.0 %) | **2.51** (85.8 %) | **5.30** (44.8 %) | **2.54** (78.4 %) |
| one temperature, backoff only | 7.28 (−0.29) | 4.82 (+0.07) | 6.04 (−0.30) | 3.96 (+0.28) |
| one temperature, metric | 7.57 (41.9 %) | 4.74 (69.8 %) | 6.34 (38.8 %) | 3.68 (67.2 %) |
| two temperatures, log, learned | 7.42 (−0.16) | 4.49 (−0.25) | 5.96 (−0.37) | 3.58 (−0.10) |
| two temperatures, log, no metric | 7.20 (−0.37) | 4.68 (−0.07) | 5.80 (−0.54) | 3.66 (−0.02) |
| 16 levels, signed, linear | 10.08 (+2.50) | 4.72 (−0.02) | 12.85 (+6.52) | 4.12 (+0.45) |
| 16 levels, signed, log | 7.48 (−0.09) | **4.28** (−0.46) | 7.55 (+1.22) | 3.39 (−0.28) |
| 16 levels, signed, log, λ=1 | 7.42 (−0.15) | 4.31 (−0.44) | 7.12 (+0.78) | **3.37** (−0.31) |
| 16 levels, positive, log | 7.63 (+0.06) | 4.54 (−0.21) | 6.28 (−0.06) | 3.61 (−0.07) |
| 16 levels, signed, log, no metric | 7.03 (−0.54) | 4.37 (−0.37) | 5.67 (−0.67) | 3.61 (−0.06) |
| 16 levels, signed, log, λ=1, no metric | **7.01** (−0.56) | 4.38 (−0.36) | **5.65** (−0.69) | 3.53 (−0.15) |

Standard errors are 0.04–0.10 bits for the banking settings and 0.05–0.25
for hotels mid. The micro-F1 of the best stored-sample model is 53–56 %
(banking mid), 77.5 % (banking large), 46–49 % (hotels mid) and 73–74 %
(hotels large).

- **Logistic regression wins clearly here**, by 1.4–2.0 bits per utterance
  on mid and by 0.8–1.8 on large, and by 5–8 points of micro-F1. On
  Banking77 the gap was a few thousandths of a bit. Multi-label prediction
  from the neighbours' labels loses to a separate linear boundary per intent.
- **The multi-scale reading is the largest gain among the stored-sample
  models.**
  - On large, the signed log ladder beats one temperature by 0.46 bits
    (banking) and 0.31 bits with the penalty (hotels), and beats the
    two-temperature contrast by 0.21 bits.
  - On mid, the ladder without a metric is best, by 0.56 and 0.69 bits.
- **With 70–160 stored utterances the trained metric hurts.**
  - Backoff only is 0.3 bits better than the metric with one temperature.
  - The signed ladder with a metric over-fits on hotels mid (+0.8 to
    +1.2 bits).
  - Without a metric, the same ladder is the best stored-sample model.
  - This matches the over-fitting seen with 10 queries per intent on
    Banking77.
- **Log space is necessary again.** Linear mixing of 16 signed levels costs
  2.5–6.5 bits on mid.
- **Positive weights give little** (−0.21 to +0.06 bits).
- **Caution about the grid edge.** On large, validation often chooses the
  highest ladder start (0.226), so a wider grid of start levels could change
  those numbers.


## 5g. Scale-space logistic regression

`sslr.py`, results in `results_sslr_*.txt`, per-split JSON dumps in
`results/sslr/`. This variant is logistic regression whose logits also
read the stored samples through softmax-like attention at several
temperatures:

    z_k(x) = b_k + w_k·x + Σ_j c_kj · f_kj(x)

- **Readings.** f_kj is the key–value reading at τ_j: the backed-off soft
  count from e^{−d/τ_j} over the stored samples, in log space. For
  multi-label tasks it is the logit, for single-label tasks the log.
- **Mixing weights.** The weights c are free. They are pulled firmly
  towards Σ_j c_kj = 1 (weight R = 100), and more mildly towards a total
  size Σ_j |c_kj| = T, with T = 1.25 or 1.5. The size target leaves room
  for negative weights. The weights start uniform.
- **Nesting.** Without readings the model is plain LR. With b = w = 0 and
  Σc = 1 it is the signed log-space ladder with a fixed cosine metric.
- **Fitting.** The readings are computed once, with leave-one-out for the
  training queries. Each fit is then convex apart from the size term:
  full-batch L-BFGS on the GPU, with the whole hyperparameter grid fitted
  together.
- **Selection.** C (for b and w), C_c (for c), T and the backoff a are
  chosen on the held-out quarter.

Two details mattered:

- **Labels never seen in training** get the smoothed frequency, as in
  sklearn. Otherwise their free bias runs off to −∞.
- **The pull towards Σc = 1 is needed.** With unconstrained c, the
  16-level fit over-fits: training bits fall to 0.4 and the coefficients
  reach ±40 on nearly collinear wide levels.

**NLU++ and Banking77 (BGE).** Test bits: per utterance for NLU++, per
label for Banking77. The difference to LR is in brackets.

| model | banking mid | banking large | hotels mid | hotels large | B77 10/class | B77 full |
|---|---|---|---|---|---|---|
| logistic regression | 5.541 | 2.449 | 5.296 | 2.472 | 0.757 | 0.342 |
| LR + one temperature, c = 1 fixed | 5.056 (−0.485) | **2.319** | 4.784 (−0.511) | 2.454 | 0.723 | 0.319 |
| LR + one temperature, c free | **5.054** (−0.486) | 2.317 | 4.779 | 2.431 | 0.722 | 0.316 |
| LR + τ, 2τ fixed +1.01/−0.01 | 5.055 | **2.319** | 4.784 | 2.455 | 0.723 | 0.318 |
| LR + τ, 2τ fixed +1.1/−0.1 | 5.050 | 2.325 | 4.782 | 2.461 | 0.722 | 0.318 |
| LR + τ, 2τ fixed +1.25/−0.25 | 5.063 | 2.335 | **4.774** | **2.401** | 0.721 | 0.316 |
| LR + τ, 2τ, c free | 5.103 | 2.353 | 4.792 | 2.443 | **0.714** | 0.318 |
| LR + 16 levels, c per class | 5.413 | 2.322 | 5.041 | 2.627 | 0.734 | 0.318 |
| LR + 16 levels, c shared | 5.282 | 2.334 | 5.154 | 2.527 | 0.716 | **0.309** |
| 16 levels only, c per class | 6.862 | 3.862 | 5.580 | 3.210 | 0.790 | 0.338 |

The "c free" one-temperature row is from the first run and the "fixed"
rows from the second. Each run fits its own models and chooses its own
hyperparameters on validation, so the rows can differ by a few
thousandths. The micro-F1 on NLU++ mid rises from 59.0 % to 66.3 %
(banking) and from 44.9 % to 54.1 % (hotels).

- **One reading added to LR gives most of the gain.** It removes 0.5 bits
  per utterance on NLU++ mid. Logistic regression had beaten every
  stored-sample model on NLU++ by 0.8–2 bits, and now it is beaten.
- **Minimal contrast is the same as no contrast.** +1.01/−0.01 matches
  c = 1 to within 0.001 bits everywhere.
- **Larger contrast gives a few thousandths up to a few hundredths.**
  +1.25/−0.25 gains 0.002–0.003 bits on Banking77 and 0.053 on hotels
  large. The hotels-large gain is within the spread across its 5 splits.
- **Free weights are chosen with contrast.** Validation always picks
  T = 1.25 or 1.5, and the learned Σ|c| is 1.25–5.7. Per-class weights
  over 16 levels over-fit on NLU++. Shared weights are best on Banking77
  full: 0.309 bits against 0.342 for LR and 0.349 for the earlier ladder.
- **The reading alone is not enough.** Without the linear part the model
  is 0.3–1.4 bits worse on NLU++.

**100 MTEB tasks** (`mteb_sweep.py`, `mteb_summary.py`,
`results_sslr_mteb.txt`).

- **Tasks.** English single-label classification tasks from MTEB, the
  benchmark that also carries Banking77: all 36 non-LegalBench tasks
  except language identification, plus 64 LegalBench tasks drawn at
  random (seeded) from 112.
- **Split.** All labeled splits are pooled, shuffled and capped at 2000,
  then halved. That gives at most 750 stored samples, 250 for validation
  and 1000 for test, with one split per task.
- **Encoder.** BGE base.
- **Models.** A lighter grid, with τ ∈ {0.08, 0.16, 0.32} and
  a ∈ {0.001, 0.003}.

The table gives the mean test bits/label over the 100 tasks, and the
paired difference to LR.

| model | mean bits | acc. | Δ vs LR (± se) | median Δ | relative | better than LR | sign test p |
|---|---|---|---|---|---|---|---|
| logistic regression | 0.5242 | 85.7 % | | | | | |
| LR + one temperature, c free | 0.5220 | 85.9 % | −0.0022 ± 0.0067 | −0.0039 | −2.6 % | 64/100 | 0.005 |
| LR + one temperature, c = 1 | 0.5240 | 85.9 % | −0.0002 ± 0.0071 | −0.0034 | −2.3 % | 63/100 | 0.009 |
| LR + τ, 2τ fixed +1.01/−0.01 | 0.5240 | 85.9 % | −0.0002 ± 0.0071 | −0.0034 | −2.4 % | 63/100 | 0.009 |
| LR + τ, 2τ, c free | 0.5208 | 85.9 % | −0.0034 ± 0.0051 | −0.0045 | −1.5 % | 62/100 | 0.015 |
| **LR + 16 levels, c shared** | **0.5111** | **86.0 %** | **−0.0131 ± 0.0054** | **−0.0101** | **−4.2 %** | **73/100** | **2.5·10⁻⁶** |

The relative column is the mean over tasks of Δ divided by LR's bits.

- **The 16-level mixture with shared weights is the clear winner.** It is
  better than LR on 73 of 100 tasks (Wilcoxon p = 1.4·10⁻⁴) and better
  than one temperature on 72.
  - On the 36 non-legal tasks it is better on 31, by 0.026 bits on
    average (median 0.020).
  - On the 64 LegalBench tasks it is better on 42, by 0.006 bits on
    average (median 0.008).
  - Its largest gains are 0.19 bits (LearnedHandsCourts), 0.14
    (ContractNLI), 0.13 (WikipediaChemFields) and 0.11 (arXiv).
  - Its largest losses are 0.27, 0.12 and 0.10 bits, on three LegalBench
    Diversity tasks with only 100–300 samples.
- **A single reading wins more often than it loses, but its mean is about
  zero.** It is better on about 63 of 100 tasks (sign test p ≈ 0.01). A few
  large losses cancel the mean: the worst is 0.57 bits on
  InsurancePolicyInterpretation, a LegalBench task with few samples. On
  the non-legal tasks a single reading is reliably better (26–27 of 36,
  −0.014 to −0.016 bits).
- **+1.01/−0.01 against c = 1:** mean +0.00002 ± 0.00002 bits, better on
  61 tasks and worse on 38. The difference is negligible.

So on a broad set the multi-scale part pays when it is mixed over many
levels with one shared signed weight vector. It does not pay as a
single-temperature correction, and it does not pay with per-class weights,
which over-fit. In the shared mixture the scale-space ladder acts as a
prior that LR corrects.


## 6. Why per-key contrast is worse at small n

1. **Too many parameters per label.** Per-key lookup adds 3 parameters per
   key. At n=1 000 there are 47 keys, so 141 extra parameters, each fitted
   from the ~20 labels near its key. At n=100: 45 parameters from 100 labels.
   A key's temperature or mix estimated from 20 noisy labels is mostly
   noise.
2. **Leave-one-out is honest for counts, not for fitted structure.** LOO
   removes a label from the counts, but that label still steers the per-key
   τ and m it is then scored with. With few parameters (the shared variant:
   3) the leak is negligible. With hundreds, the optimizer fits the noise.
   Observed at n=300: training LOO **1.48** bits vs 1.84 for the shared model,
   while test excess was **0.93** vs 0.36. Training bits go down, test bits go up.
3. **The description length is under-charged.** A Gaussian prior with σ=1 per
   parameter costs almost nothing. A two-part MDL code would charge on the
   order of ½·log₂ n bits per parameter: at n=1 000, 141 × 5 ≈ 700 bits ≈
   0.7 bits/label, more than the per-key model could ever gain. That cost per
   label falls like (log n)/n, while the benefit of local contrast is a fixed
   amount per label, so above some n the per-key model must win. That is
   what the data shows: worse until ~3 000, best from 10 000 on.
4. **Amplification makes mistakes expensive.** With m > 0, a wrong sharp
   prediction is raised to the power (1+m). Log loss is unbounded, so a few
   overconfident errors dominate: 3.2 bits/label excess at n=100. The hardened
   per-key form (nearest key, then amplified) is worst of all.

**Fix (not yet implemented):** let the bits decide how local the contrast is.
Charge per-key deviations a real description length (learned or held-out-chosen σ,
or ~½·log₂ n bits each), or grow per-key parameters out of the global ones as
a key's evidence grows. The model then behaves like the shared variant at
small n and like the per-key variant at large n.

## 6b. Interpolable output embeddings, with many more keys than classes

Target setting: the output lives in a space where **convex combinations mean
something**, and there are **few classes but many keys** (K ≫ C, e.g.
thousands of keys for a handful of outcomes). The keys then do not stand for
classes. They tile the input space finely, and each carries a *continuous*
output. The table becomes a learned, sparse, scattered-node version of a 3-D
colour LUT: a general interpolating function.

### Where interpolation is valid

| output space | interpolates well? |
|---|---|
| physical quantities, calibrated sensor values | yes |
| perceptual colour spaces (Oklab, CIELAB), log-spectra, log-gains | yes, by design |
| positions, displacements, velocities | yes |
| rotations / orientations | not linearly: use a tangent-space (log-map) or 6-D representation |
| expectation parameters of distributions (means, second moments) | yes: interpolating moments is moment matching |
| latent spaces trained to be smooth (VAE, flows, some diffusion latents) | roughly. **Test it** |
| generic text/image embeddings decoded by a generator | often not: midpoints may decode to nonsense |

The condition can be **checked and put in the certificate**: for nearby
observed pairs (x₁,y₁), (x₂,y₂), compare the observed outcome near the midpoint
of x₁ and x₂ with the decoded interpolation of y₁ and y₂. Report the error in
the output units, or in bits at the declared precision. A space that fails
the test gets nearest-value decoding instead of interpolation.

### Values become counted Gaussian statistics

The counting principle carries over from class counts to continuous outputs.
Each key keeps soft sufficient statistics rather than trained weights:

```
Nᵢ = Σⱼ wᵢ(xⱼ)      Sᵢ = Σⱼ wᵢ(xⱼ)·yⱼ      Qᵢ = Σⱼ wᵢ(xⱼ)·yⱼyⱼᵀ
μᵢ, Σᵢ  from (Nᵢ, Sᵢ, Qᵢ) with a conjugate (Normal–Inverse-Wishart) prior that
        backs off to the blurred / parent statistics
```

These are closed-form, adaptive, auditable, and leave-one-out is still closed
form. Gradients still train only the addressing (metric, temperatures,
contrast).

Two read-outs from the same table, chosen by bits:

- **Interpolated:** `ŷ(x) = Σᵢ wᵢ μᵢ`, with a variance that combines the
  within-key spreads Σᵢ and the spread between keys. Right when the output varies
  smoothly with x.
- **Mixture:** `p(y|x) = Σᵢ wᵢ · N(y; μᵢ, Σᵢ)`. Right when there are
  genuine alternatives (multimodal outcomes). Interpolating between two
  modes would predict a value that never happens.

The gap in bits between the two read-outs is itself diagnostic: it tells,
region by region, whether the domain is "smooth function" or "choice between
alternatives". For continuous outputs, bits are counted at a declared
measurement precision δ: −log₂(p(y)·δᵐ).

### Contrast in a linear output space

In vector form the contrastive read is

```
ŷ = ŷ_high + (1 + m)·(ŷ_low − ŷ_high)
```

which is unsharp masking of the function. It is valid because the space is
linear, and it is *bounded*: ŷ stays within (1+|m|)·diam of the stored values
read at the blurred temperature. So m > 0 can extrapolate past the
convex hull, by a stated, checkable amount. For the mixture read-out, the
contrast applies to the log-density as before.

### Using K ≫ C

- **Keys for structure, not classes.** Many keys per class model each
  class's manifold piece by piece. The same table can also carry class counts,
  so one lookup returns "which outcome" and "its continuous parameters"
  (e.g. material type and its reflectance; fault class and its severity).
- **Place keys where the output changes.** Run k-means on the joint
  `[x, λ·y]` during training, but address with x only. Keys concentrate where
  y varies fast and thin out where it is flat. This is adaptive LUT
  resolution.
- **Cost.** Use top-k or product keys so each query touches O(k) of thousands
  of keys. Leave-one-out training costs O(N·K) without a 3-D tensor (closed
  form, §3).
- **Overfitting.** Many keys means few points per key. The prototype's lesson
  applies (§6): per-key parameters need a description-length charge, and
  backing off to the blurred statistics (shrinkage) does most of the work.

### Example domains

Colour correction and tone mapping (literally 3-D LUTs, here learned and
sparse); sensor calibration; pixel and residual prediction in codecs
(the continuous distribution of the next value given its context);
surrogate models of physical simulations; state → action maps in control;
audio timbre / spectral mapping; image or text embedding → named numeric
attributes.

### Prototype extension

A continuous-output version of `proto/`: inputs as now; outputs y ∈ ℝᵐ that
are a smooth nonlinear function of x, with class-dependent manifolds,
heteroscedastic noise and some deliberately multimodal regions. Compare,
in bits at precision δ:

- interpolated vs mixture read-out, with and without contrast;
- an MLP with Gaussian output and a mixture density network.

Also report the interpolation-validity test, and the region map of
"smooth vs alternatives".

## 7. Open questions and next steps

- Choose the prior width σ (and the number of keys K) by bits, not by hand.
- A combination rule that survives hardening. The geometric amplification is
  fragile when the sharp reading is nearest-key.
- Why the multi-scale part gives so little on this problem, and a test problem
  where density and boundary sharpness vary strongly across the input space.
- Choosing temperature, step count and penalties on held-out training data
  instead of the test set.
- Multidimensional outcomes (patches, sensor vectors), where the NCE form
  with the blurred reading as noise distribution replaces exact likelihood.
- Compare against gradient-boosted trees as the stronger tabular baseline.

## 8. Reproduce

```
cd proto
python3 run.py                                             # n = 100 … 10 000, 3 seeds (~10 min)
python3 run.py --sizes 30000 100000 --seeds 2 \
               --methods mlp soft shared local --max-keys 64   # scaling
python3 run.py --sizes 1000 --seeds 1 --methods shared local   # quick check
python3 pointwise.py                                       # one key per sample, ladders
python3 temp_grid.py 100 300 --seeds 5 --cosine            # best fixed temperature
python3 contrast_grid.py 100 300 --seeds 5                 # fixed +1.25 / −0.25 contrast
python3 varscale.py varscale 300 --seeds 6                 # validation-chosen τ, varying density
python3 varscale.py standard 1000 --seeds 4 --device cuda  # on a GPU
python3 banking77_embed.py BAAI/bge-base-en-v1.5           # needs cache/banking77/{train,test}.csv
python3 banking77.py bge-base-en-v1.5 --shots 10 --seeds 5 --levels 14
python3 nlupp.py banking mid --runs 10                     # needs cache/nlupp/ (proto/README.md)
python3 nlupp.py hotels large --runs 5
python3 sslr.py nlupp banking mid --runs 10                # scale-space LR (--fixed: fixed contrasts)
python3 sslr.py banking77 bge-base-en-v1.5 --runs 2
python3 mteb_sweep.py select && python3 mteb_sweep.py embed   # 100 MTEB tasks
python3 sslr.py mteb EmotionClassification.v2 --sweep --runs 1 --backoff 0.001 0.003 \
                --dump results/sslr/mteb/EmotionClassification.v2.json   # one task of the sweep
python3 mteb_summary.py
```
