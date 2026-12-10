# Contrastive Multi-Scale Softmax: reading one key–value model at several temperatures

Jyrki Alakuijala

*Draft. Sections 1–3 describe the method; Section 5 reports a synthetic
experiment, two text benchmarks and a sweep over 100 MTEB classification tasks. The results are
preliminary and partly negative, and are stated
as such.*

## Abstract

A soft key–value context model predicts by attention over a set of keys, each
of which holds counted statistics of the outcomes seen near it. The
temperature of that attention sets the scale at which the context is read: a
low temperature reads the nearest keys, a high temperature reads a
neighbourhood. We treat temperature as a scale axis, in the sense of
scale-space, and define the *contrastive multi-scale softmax* (contmus): the
same model is read at two or more temperatures, and the prediction is formed
from the sharp reading together with its difference from the blurred ones.
In log-probability space this is a geometric extrapolation that sharpens or
backs off depending on its sign; the amount of contrast and the temperatures
can depend on the evidence behind the query or on the keys it reads. All
values are counted rather than trained, the few structural parameters are
trained on leave-one-out code length, and every model is scored in bits
against the exact Bayes floor of a synthetic problem. On that problem the
key–value models need fewer samples than a small neural network between 300
and 10 000 samples. The evidence for the contrastive part is mixed. On the
synthetic problem it contributes little: an evidence-gated two-temperature
reading gains 0.02–0.04 bits per label over a single temperature at
1 000–3 000 samples, a 16-level temperature ladder adds nothing, and a fixed
contrast is not better than one well-chosen temperature. On Banking77 intent
classification over frozen sentence embeddings, a learned log-space contrast
between two temperatures improves on a single temperature by 0.06–0.14 bits
with one encoder and by 0.01 bits or not at all with another; with that
encoder and the full training set, a signed 16-level ladder in log space
gains 0.085 bits and matches logistic regression on the same embeddings,
and with the other it gains 0.05 bits and comes within 0.005. With 10
queries per intent the ladder over-fits unless its negative weights are
penalized. On the multi-label NLU++ intents the signed ladder improves on a
single temperature by 0.3–0.7 bits per utterance, but logistic regression
stays ahead by 0.8–2 bits. Used instead as an offset inside logistic
regression, the scale-space reading reverses that. On NLU++ it gains up to
0.5 bits per utterance over logistic regression. Over 100 MTEB
classification tasks, a 16-level mixture with one signed weight vector
shared by all classes lowers the code length on 73 of 100 tasks, by 4.2 %
on average ($p = 2.5 \cdot 10^{-6}$, sign test). A minimal two-temperature
contrast ($+1.01/-0.01$) is indistinguishable from a single temperature.
We describe the method
and the evidence, and what would have to be true for the multi-scale
reading to pay off.

## 1. Introduction

Context modelling, as used in data compression, predicts the next symbol
from statistics collected in the same context earlier. It is data-efficient
and its parameters are counts, which can be inspected, updated online and
charged an exact description length. Its weakness is the hard context: two
situations are either the same context or unrelated, so a rare context has
too few counts, and practical systems add a hand-built chain of backoff to
shorter contexts.

Attention gives a soft version of the same structure. A query is compared
with a set of keys, the comparison is turned into weights by a softmax, and
the prediction is the weighted mixture of what the keys hold. The softmax
temperature decides how many keys a query reads. That choice is a trade-off
between bias and variance and has no single right answer: a dense region
supports a narrow reading, a sparse one needs a wide reading, and the best
width shrinks as data accumulates (in our experiments from 22.6 at 30 samples
to 0.5 at 3 000).

This suggests reading the model at several temperatures at once, in the way
scale-space methods in image analysis look at an image at several blur
radii. The difference between a sharp and a blurred reading is then the
analogue of a band-pass, or centre–surround, response: it isolates what the
specific context says beyond its neighbourhood. Using that difference with a
positive sign sharpens the prediction; using it with a negative sign is
shrinkage towards the neighbourhood, a continuous form of backoff. The same
construction, in the form of a contrast between a conditional and a less
conditional prediction, is familiar from classifier-free guidance and from
contrastive decoding.

The contributions of this draft are:

1. A formulation of temperature scale-space for soft key–value context
   models in which the blurred reading is *the same model*, with the same
   counted values, read at a higher temperature (Section 3.2).
2. A contrastive read-out in log-probability space whose strength can depend
   on the evidence behind the query or be stored per key (Sections 3.3–3.4).
3. Training in which values are counted and only structure is learned by
   gradient, on a leave-one-out code length computed in closed form
   (Section 3.5).
4. An evaluation in bits against a known Bayes floor, including the negative
   results (Section 5).

## 2. Background

**Soft context models.** Kernel density classifiers, Nadaraya–Watson
regression, mixture-of-experts gates and attention all predict with a
normalized kernel over stored items. Our model belongs to this family, with
the constraint that the stored values are sufficient statistics accumulated
by counting.

**Scale-space.** A scale-space represents a signal by a one-parameter family
of progressively smoothed versions; differences between adjacent scales form
a band-pass decomposition (difference of Gaussians, Laplacian pyramid). For a
Gaussian kernel over keys, the temperature $\tau$ is the squared kernel width,
so readings at increasing $\tau$ are progressively smoothed versions of the
same predictive function.

**Contrast between predictions.** Combining two predictive distributions as
$p_1^{1+m} / p_2^{m}$ amplifies the features of $p_1$ that $p_2$ lacks. Here
both distributions come from one set of parameters and differ only in the
read-out temperature.

**Code length as the objective.** All quantities are reported in bits per
label, $-\log_2 p(y \mid x)$, averaged over a test set, and as the excess
over the Bayes floor $H(Y \mid X)$, which is known exactly for the synthetic
generator.

## 3. Method

### 3.1 Soft key–value context model

Inputs are vectors $x \in \mathbb{R}^D$, outcomes are labels
$y \in \{1,\dots,C\}$. The model has $K$ keys $k_i \in \mathbb{R}^D$ and a
diagonal metric $s \in \mathbb{R}^D_{>0}$:

$$d_i(x) = \lVert s \odot (x - k_i) \rVert^2 .$$

A reading at temperature $\tau$ is a softmax over keys followed by a mixture
of the keys' outcome distributions:

$$w_i(x;\tau) = \frac{\exp(-d_i(x)/\tau)}{\sum_j \exp(-d_j(x)/\tau)}, \qquad
p(y \mid x;\tau) = \sum_i w_i(x;\tau)\, P_i(y).$$

The values are soft counts with Dirichlet backoff to the class prior $\pi$:

$$n_i(y) = \sum_{j} w_i(x_j;\tau_0)\,[y_j = y], \qquad
N_i = \sum_y n_i(y), \qquad
P_i(y) = \frac{n_i(y) + a\,\pi(y)}{N_i + a},$$

where the sum runs over the training points, $\tau_0$ is the counting
temperature and $a > 0$ is the backoff strength. Counts are not gradient
parameters.

Two placements of keys are used. *Clustered keys*: $K$ keys placed by
k-means in the learned metric. *Stored samples*: every training point is a
key and its label is the value, so that with $a \to 0$ each reading is a
softmax-weighted vote of the training labels; a training point never reads
its own key.

### 3.2 Temperature scale-space

For a ladder $\tau_0 < \tau_1 < \dots < \tau_{L-1}$ the readings
$p_\ell(y \mid x) = p(y \mid x;\tau_\ell)$ form a scale-space of the
predictive distribution. As $\tau \to 0$ the reading becomes the nearest
key, a hard context; as $\tau \to \infty$ it becomes the average over all
keys, which is close to the prior.

The blurred readings use *the same counts* as the sharp one. Only the
read-out weights $w_i(x;\tau_\ell)$ change. A multi-scale model therefore
has the parameters of the single-scale model plus the temperatures and the
combination weights: three global parameters in the two-temperature case.

### 3.3 Contrastive read-out

With a sharp reading $p_{\text{low}}$ at $\tau_{\text{low}}$ and a blurred
reading $p_{\text{high}}$ at $\tau_{\text{high}} > \tau_{\text{low}}$, the
contrastive softmax is

$$\log p(y \mid x) = (1 + m(x))\,\log p_{\text{low}}(y \mid x)
 - m(x)\,\log p_{\text{high}}(y \mid x) - \log Z(x),$$

with $Z(x)$ normalizing over $y$. Equivalently, it is a softmax over the
outcomes whose logits are the sharp log-probabilities plus $m$ times the
*contrast* $\log p_{\text{low}} - \log p_{\text{high}}$.

- $m > 0$ amplifies what the specific context knows beyond its
  neighbourhood.
- $m < 0$ shrinks the prediction towards the neighbourhood (backoff).
- $m = 0$ is the single-temperature model, so the contrastive model contains
  it.

The combination can also be taken linearly in probability,
$(1+m)\,p_{\text{low}} - m\,p_{\text{high}}$, which generalizes to $L$ levels
with signed weights $c_\ell$, $\sum_\ell c_\ell = 1$. This form can leave the
simplex and has to be clamped and renormalized; the log-space form is always
a valid distribution.

The amount of contrast is gated by the evidence behind the query:

$$m(x) = \alpha_0 + \alpha_1 \log\bigl(1 + e(x)\bigr), \qquad
e(x) = \sum_i w_i(x)\,N_i ,$$

so that a query supported by few counts can back off and a well-supported
one can sharpen.

The per-sample contrast, $\log_2 p_{\text{low}}(y)/p_{\text{high}}(y)$ at the
observed label, is the number of bits the specific context contributes
beyond its neighbourhood. Summed per key, it is a map of where the model
holds information.

### 3.4 Per-key temperatures and contrast

Each key may carry its own $(\tau_{\text{low},i}, \tau_{\text{high},i}, m_i)$
at the same position as its counts, so that one lookup returns values,
temperatures and contrast. With per-key temperatures the weights need the
Gaussian normalizer,

$$w_i(x) \propto \exp\!\Bigl(-\frac{d_i(x)}{\tau_i} - \frac{D}{2}\log \tau_i\Bigr),$$

without which a key with a large temperature has a large weight everywhere.
With it, the weights are the responsibilities of a Gaussian mixture with
per-component widths. The contrast is then
$m(x) = \sum_i w_{\text{low},i}(x)\, m_i + \alpha_1 \log(1 + e(x))$.
Each per-key parameter is a deviation from the global value under a Gaussian
prior, which stands in for its description-length cost.

### 3.5 Training

Gradients train only the structure: the metric $s$, the temperatures, the
contrast parameters and the backoff strength $a$, about $D + 4$ parameters in
the global variants. Keys are placed by k-means in the current metric and
re-placed between rounds of gradient steps.

The objective is the leave-one-out code length of the training labels: each
label is coded with counts that exclude its own contribution. For the mixture
read-out this has a closed form that avoids an $N \times K \times C$ tensor,

$$p_n(c) = \sum_k A_{nk}\,\bigl(n_k(c) + a\,\pi_c\bigr)
 - [c = y_n] \sum_k A_{nk}\, w_{nk}, \qquad
A_{nk} = \frac{w^{q}_{nk}}{N_k - w_{nk} + a},$$

where $w_{nk}$ is the counting weight of point $n$ at key $k$ and $w^q_{nk}$
its read-out weight.

Leave-one-out is an honest estimate only for a small structure. When the key
coordinates themselves are trained by gradient, the objective is gamed: keys
carve cells that contain only same-class points, and test performance falls
below that of the class prior. Per-key parameters leak in the same way, more
mildly (Section 5).

### 3.6 Scale-space logistic regression

The read-outs above can also enter a discriminative model as an offset. For
class $k$ and query $x$,

$$z_k(x) = b_k + w_k^\top x + \sum_{j=1}^{L} c_{kj}\, f_{kj}(x),$$

where $f_{kj}$ is the reading at temperature $\tau_j$ in log space: $\log
p_{\tau_j}(k \mid x)$ for a single label, followed by a softmax over $k$,
and the log-odds $\operatorname{logit} p_{\tau_j}(k \mid x)$ for a
multi-label task. Here every stored sample is a key, and the metric is the
fixed cosine distance. Training queries read with leave-one-out.

The level weights are free but regularized, firmly towards $\sum_j c_{kj} = 1$
and more mildly towards a total size $\sum_j |c_{kj}| = T$ with $T \in
\{1.25, 1.5\}$. The size target leaves room for a contrast with negative
weights. The objective is

$$\frac{1}{n}\sum_i -\log p(y_i \mid x_i)
 + \frac{\lVert w\rVert^2 + \lVert b\rVert^2}{2Cn}
 + \frac{R\sum_k (\sum_j c_{kj} - 1)^2 + \sum_k (\sum_j |c_{kj}| - T)^2}{2C_c n},$$

with $R = 100$. The weights $c$ are either per class or shared by all
classes. With $c = 0$ the model is logistic regression. With $w = b = 0$
and $\sum_j c_j = 1$ it is the signed log-space ladder of Section 3.3. The
readings are computed once, so the fit is convex apart from the size term.

## 4. Experimental setup

**Problem.** Five classes in eight dimensions, four informative and four
pure noise. Each class is a mixture of Gaussian, Student-t (3 degrees of
freedom) and rotated Laplace components drawn mostly from a bank shared
between classes, so classes overlap heavily. Priors are unequal and 5 % of
labels are replaced by random ones. The Bayes floor is 1.577 bits per label.
A second problem, *varscale*, multiplies each component's width by its own
factor, log-uniform in 0.15–2.5, so that density varies strongly across the
input space (floor 1.274).

**Models.** Class prior; hard k-means contexts with Dirichlet counts; a
2×64 ReLU network with early stopping; the single-temperature key–value
model; the two-temperature contrastive model with global parameters; the
per-key variant; and the stored-sample model with one temperature, with a
16-level ladder, with a fixed contrast, and with per-sample temperatures.

**Protocol.** Training sets of 100 to 100 000 samples, a test set of 20 000,
two to six training sets per size. Results are the mean excess over the
Bayes floor in bits per label.

## 5. Preliminary results

Excess bits per label, clustered keys capped at 64, mean of three runs:

| model | n=100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| class prior | 0.660 | 0.647 | 0.631 | 0.629 | 0.628 |
| hard k-means contexts | 0.864 | 0.704 | 0.560 | 0.442 | 0.395 |
| neural network | 0.599 | 0.531 | 0.334 | 0.194 | 0.105 |
| single temperature | 0.581 | 0.326 | 0.210 | 0.141 | 0.117 |
| contrastive, global | 0.817 | 0.326 | 0.172 | 0.117 | 0.111 |

**The soft key–value model is data-efficient.** From 300 to 3 000 samples it
is 0.05–0.2 bits closer to the floor than the network. With 64 keys it
plateaus near 0.1 bits and the network overtakes it from 30 000 samples;
with up to 256 keys the per-key model stays ahead of the network at 10 000
and 30 000 samples and is level with it at 100 000 (0.028 against 0.029).

**The contrastive reading helps a little in the middle range.** The global
two-temperature model gains 0.04 bits at 1 000 samples and 0.02 at 3 000
over a single temperature; it is equal at 300 and worse at 100. The learned
gate has the expected form at larger sizes, for example
$m \approx -3.0 + 0.9 \log(1 + e)$: back off below about 20 counts, sharpen
above. An ablation at 3 000 samples cannot separate the log-space form from
the linear one, or the evidence gate from a constant; only the linear form
with a constant mix is clearly worse.

**More scales do not help on the synthetic problem.** A 16-level ladder with learned weights adds
nothing with stored samples or clustered keys. Positive weights collapse
onto one level; signed weights oscillate between neighbouring levels unless
penalized.

**A fixed contrast is not better than one temperature.** With the
temperature chosen on held-out training data, a fixed linear contrast of
+1.25 / −0.25 at a ratio of 2 changes the excess by +0.026, +0.001 and
−0.002 bits at 300, 1 000 and 3 000 samples on the standard problem, and by
+0.033, +0.007 and +0.009 on varscale, the problem built to favour a
multi-scale reading.

**Local temperatures are sensitive to over-fitting.** Per-key parameters
make the model worse below about 3 000 samples and best from 10 000.
Per-sample temperatures with a smoothness penalty gain 0.003–0.008 bits on
the standard problem and nothing on varscale; with long training the gain
disappears.

**The metric matters more than the temperature.** Learning the per-dimension
metric with one temperature gives 0.172 at 1 000 samples; learning 16
temperature weights with a fixed metric gives 0.343.

### 5.1 Banking77

Banking77 has 77 intents, 10 003 training and 3 080 test queries. Queries are
embedded by a frozen sentence encoder and the stored-sample model reads
squared distances between unit-length embeddings. A quarter of the training
data is held out to choose the temperature. Test bits per label and
accuracy, with 10 queries per intent (5 draws) and with the full training
set (2 splits):

| model | MiniLM, 10 per class | MiniLM, full | BGE, 10 per class | BGE, full |
|---|---|---|---|---|
| logistic regression | 0.950, 82.1 % | 0.417, 92.0 % | 0.749, 85.8 % | 0.347, 93.4 % |
| one temperature, backoff trained | 1.213, 80.6 % | 0.529, 91.8 % | 0.939, 85.5 % | 0.447, 93.5 % |
| one temperature, metric trained | 1.110, 79.9 % | 0.474, 91.5 % | 1.007, 84.0 % | 0.434, 93.2 % |
| log-space contrast +1.25 / −0.25 | 1.129, 79.7 % | 0.460, 91.8 % | 0.933, 84.3 % | 0.400, 93.2 % |
| log-space contrast, learned weights | 1.135, 79.5 % | 0.464, 91.9 % | 0.871, 84.3 % | 0.372, 93.4 % |

(MiniLM: all-MiniLM-L6-v2, 384 dimensions; BGE: bge-base-en-v1.5, 768
dimensions.)

On BGE embeddings the learned contrast between $\tau$ and $2\tau$ is better
than a single temperature on every draw, by 0.136 ± 0.005 bits with 10
queries per intent and by 0.062 ± 0.001 on the full set. The learned weights
are about $(+1.6, -0.6)$ and $(+1.5, -0.5)$: the model sharpens, with more
contrast than the fixed setting, while a back-off mix with positive weights
is worse than one temperature in every setting. On MiniLM embeddings the
gain is 0.014 bits on the full set and absent with 10 per class; there the
trained metric absorbs the temperature. The linear form of the contrast
fails at low temperatures, where clamped negative probabilities cost more
than 6 bits. Logistic regression on the same embeddings remains ahead in
bits in all four settings, by 0.025 bits against the learned contrast on the
full BGE set, with equal accuracy.

A ladder of 16 temperatures from 0.005 to 0.905, mixed in log space with a
signed weight vector that sums to one, closes that gap on the full BGE set:
0.350 bits against 0.347 for logistic regression and 0.372 for the
two-temperature contrast. The learned weights have a centre–surround shape,
positive around $\tau = 0.03$–$0.11$ and negative on the wide levels.
Positive weights collapse onto a single level and gain at most 0.016 bits;
the same signed ladder mixed linearly gains 0.017. With 10 queries per
intent the signed ladder over-fits unless negative weights are penalized,
and with the penalty it equals the two-temperature contrast (0.871).
On MiniLM embeddings the same ladder reaches 0.422 bits on the full set,
within 0.005 of logistic regression and 0.05 better than the best single
temperature; with 10 queries per intent every ladder is worse than a single
temperature. The learned weights remain peaked at the level they start on,
so the start temperature acts as a hyperparameter (0.014 bits between the
two starts tried).

### 5.2 NLU++

NLU++ (banking: 2071 utterances, 48 intents; hotels: 1009 utterances, 40
intents) comes from the same collection as Banking77 and is multi-label. We
predict each intent as a yes/no outcome from the stored samples' labels, and
in log space we mix log-odds rather than log-probabilities. We use BGE
embeddings and the dataset's 20 folds. *mid* trains on 2 folds (95–210
utterances) and tests on the other 18. *large* trains on 18 and tests on 2.
A quarter of each training set chooses the hyperparameters, including the
ladder's start level. Test bits per utterance, summed over intents:

| model | banking mid | banking large | hotels mid | hotels large |
|---|---|---|---|---|
| logistic regression | **5.59** | **2.51** | **5.30** | **2.54** |
| one temperature, metric | 7.57 | 4.74 | 6.34 | 3.68 |
| two temperatures, log, learned | 7.42 | 4.49 | 5.96 | 3.58 |
| 16 levels, signed, log | 7.48 | 4.28 | 7.55 | 3.39 |
| 16 levels, signed, log, $\lambda=1$, no metric | 7.01 | 4.38 | 5.65 | 3.53 |

Logistic regression is far ahead on this task: 1.4–2.0 bits per utterance
on mid and 0.8–1.8 on large, with 5–8 points higher micro-F1. Among the
stored-sample models, the signed log-space ladder gives the largest gains.
On large it improves on one temperature by 0.46 bits (banking) and 0.31
bits with the penalty (hotels), and on the two-temperature contrast by
about 0.2 bits. On mid the trained metric over-fits, and the ladder without
a metric is best, 0.56–0.69 bits better than one temperature. Linear mixing
of the signed ladder again fails, costing 2.5–6.5 bits on mid. On large,
validation often chose the highest start level offered, so the ladder
numbers there may improve with a wider grid.

### 5.3 Scale-space logistic regression, and 100 MTEB tasks

On NLU++, adding one reading (one temperature, weight near 1) to logistic
regression removes about 0.5 bits per utterance with two training folds:

- banking: 5.54 → 5.06 bits, micro-F1 59 % → 66 %;
- hotels: 5.30 → 4.78 bits, micro-F1 45 % → 54 %.

With 18 training folds it removes 0.13 bits (banking) and 0.02 bits
(hotels). On Banking77 with BGE embeddings it removes 0.034 bits per label
with 10 samples per class and 0.023 with the full set.

The contrast adds little on top of that reading:

- A fixed $+1.01/-0.01$ mix of $\tau$ and $2\tau$ is indistinguishable
  from the single reading, within 0.001 bits in every setting.
- $+1.25/-0.25$ changes the result by a few thousandths in most settings.
  In one setting it is 0.05 bits better, which is within the spread across
  its splits.
- With 16 levels, weights shared by all classes give the best Banking77
  result of this study: 0.309 bits per label against 0.342 for logistic
  regression. Per-class weights over-fit on NLU++.

To test on a broader set, we took 100 English single-label classification
tasks from MTEB, which also carries Banking77: the 36 non-legal tasks and
64 LegalBench tasks drawn at random. All labeled splits of each task are
pooled, capped at 2000 samples and halved, giving at most 750 stored, 250
validation and 1000 test samples. The encoder is BGE base. Test bits per
label, averaged over tasks:

| model | mean bits | Δ vs LR | median Δ | better than LR | sign test $p$ |
|---|---|---|---|---|---|
| logistic regression | 0.5242 | | | | |
| + one temperature, $c = 1$ | 0.5240 | $-0.0002 \pm 0.0071$ | $-0.0034$ | 63/100 | 0.009 |
| + $\tau, 2\tau$ at $+1.01/-0.01$ | 0.5240 | $-0.0002 \pm 0.0071$ | $-0.0034$ | 63/100 | 0.009 |
| + $\tau, 2\tau$, $c$ free | 0.5208 | $-0.0034 \pm 0.0051$ | $-0.0045$ | 62/100 | 0.015 |
| + 16 levels, $c$ shared | **0.5111** | $\mathbf{-0.0131 \pm 0.0054}$ | $\mathbf{-0.0101}$ | **73/100** | $2.5 \cdot 10^{-6}$ |

- **The shared 16-level mixture is the clear winner.** It is better than
  logistic regression on 73 of 100 tasks (Wilcoxon $p = 1.4 \cdot
  10^{-4}$), by 4.2 % of the code length on average.
  - On the non-legal tasks it is better on 31 of 36, by 0.026 bits.
  - On LegalBench it is better on 42 of 64, by 0.006 bits.
  - Its losses are concentrated on small LegalBench tasks.
- **A single reading wins more often than it loses, but its mean gain is
  about zero.** It wins on 63 tasks, but a few large losses on small
  LegalBench tasks cancel the mean.
- **The minimal contrast is negligible.** Against $c = 1$ it differs by
  $+0.00002 \pm 0.00002$ bits.

Caveats. Several of the earlier comparisons selected temperatures and
penalties on the test set; the validation-based comparison uses two to six
training sets per size. Differences of a few thousandths of a bit are within
run-to-run variation. There is one synthetic problem family and two text
benchmarks (NLU++ with one encoder only) plus the 100-task MTEB sweep with
one split per task, and no gradient-boosting baseline. The full
Banking77 results use two validation splits of a single training set.

## 6. Discussion and open questions

On the synthetic problem the benefit comes from the soft, counted,
metric-learned context model, and little from reading it at several scales;
on Banking77 the contrast helps with one encoder and hardly with the other.
The clearest positive result is the hybrid of Section 3.6. It mixes the
whole ladder with a single signed weight vector and lets logistic
regression correct the mixture, and it is better than logistic regression
on most of 100 tasks. The per-class and per-key forms have more freedom and
over-fit, and the single contrast pair adds almost nothing. Three
explanations for the weak cases are open.

1. *The problem does not need it.* A single well-chosen temperature may be
   near-optimal when the label noise and class overlap, rather than the
   kernel width, limit the prediction. The varscale problem was a first
   attempt to change that and did not.
2. *The reading is too global.* One pair of temperatures for the whole input
   space cannot follow local density. Local temperatures can, but their cost
   in description length is currently under-charged, so they over-fit at
   small sizes. Charging each local deviation on the order of
   $\tfrac12 \log_2 n$ bits, or growing local parameters as a key's evidence
   grows, is the next step.
3. *The combination rule is fragile.* Amplification raises a wrong sharp
   prediction to the power $1+m$, and log loss is unbounded. The hardened
   form, in which the sharp reading is the nearest key, is unreliable for
   the same reason.

Further work: an exact two-part code for parameters and structure; outcomes
in a continuous space, where the contrast becomes unsharp masking of the
predicted function and the blurred reading can serve as the noise
distribution for noise-contrastive estimation; and prediction of real
signals, for which the method is intended.

## Reproducibility

Code and raw outputs are in `proto/` and `proto/results/`; the commands are
listed in `ContrastiveSoftmax.md` §8. The longer account of every experiment,
including the ones summarized here, is in `ContrastiveSoftmax.md` §5–6.
