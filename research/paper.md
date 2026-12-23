# Contrastive Multi-Scale Softmax: reading one key–value model at several temperatures

Jyrki Alakuijala

*Draft (updated 2026-12-15). Sections 1–3 describe the method, including exact
full-grid Bayesian model averaging and the intrinsic-dimension scaling of the
optimal temperature; Section 5 reports the synthetic experiment, Banking77,
NLU++, a 100-task MTEB benchmark with ablations and a 78-idea improvement
search, 29 encoders and non-text domains, multilingual experiments, and
language-model experiments. Negative results are reported alongside positive
ones.*

> **Follow-up, 2026-12-21.** The [encoder experiments](mteb_report.md#encoder-alignment-and-classification) and [MPNet comparison](mpnet_extension.md) extend the December 15 draft. The original experiments below retain their original baselines.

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
trained on leave-one-out code length, and every model is scored in bits.

On a synthetic classification problem with a known Bayes floor, the soft
key–value models need fewer samples than a small neural network between 300
and 10 000 samples, while the contrastive part adds little. On Banking77
over frozen sentence embeddings, a signed 16-level log-space ladder gains
0.05–0.085 bits over a single temperature and matches logistic regression.
Used instead as an offset inside logistic regression (*scale-space logistic
regression*, SSLR), the shared 16-level ladder gains up to 0.5 bits per
utterance on NLU++ and lowers code length on 143 of 200 MTEB runs (100 tasks
× BGE and MiniLM, low-$C$ baseline) by $-0.0241$ bits/label ($-0.0148$ on BGE,
$-0.0334$ on MiniLM), with the largest gains on topic tasks and rare classes
and losses on templated legal tasks (*Diversity*). Ablations on BGE resolve
the role of the negative surround: without a linear head it saves $+0.0751$
bits/label on 90/100 tasks (and $-0.055$ bits/token in multi-scale kNN-LM),
whereas with a linear head $W x$ absorbs most of the broad background
surround. Replacing single-setting validation selection by exact full-grid
Bayesian model averaging (BMA) over the already-fitted SSLR and LR grids
gains a further $-0.0109$ bits/label at zero extra training cost ($-0.0350$
against single-$C$ LR, 149/198 non-tied, $p = 6.3\cdot 10^{-13}$; and
$-0.0228 \pm 0.0026$ against full-grid LR-BMA, 151/198, $p = 6.4\cdot 10^{-14}$)
and removes every losing task family. Across 78 tested improvement ideas, gains
come almost exclusively from additional information banks (second encoder,
character $n$-grams, token MaxSim, label spreading, shrunk whitening), steadier
selection/BMA, and refitting on all labelled data; all nine gates on $c$,
memory pruning, and backoff variants lose or are neutral. Honest validation selection over the
winning single-bank models reaches $-0.0488$ bits/label over the reference
($-0.0278$ BGE, $-0.0698$ MiniLM). Across 19 frozen text encoders spanning an
11× range in nearest-neighbour distance $d_1$, the fitted temperature peak
obeys $\tau_{\text{peak}} / d_1 \approx 0.17$, which we derive as the
intrinsic-dimension locality phase transition $\tau / d_1 \sim 2 / d_{\text{int}}$.
The method transfers to multilingual classification ($-0.041$ on BGE-M3;
$-0.082$ with pooled centred memory; $-0.220$ with a translated second bank),
images ($4/4$), tabular data ($5/7$), and language models (signed multi-scale
kNN-LM and multi-temperature MoE routing).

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
   counted values, read at a higher temperature (Section 3.2), together with
   a contrastive read-out in log-probability space and closed-form
   leave-one-out training (Sections 3.3–3.5).
2. *Scale-space logistic regression* (SSLR), which enters a signed 16-level
   log-space ladder as a regularized offset inside logistic regression
   (Section 3.6), plus exact full-grid Bayesian model averaging over the
   already-fitted SSLR and LR grids at zero extra training cost (Section 3.7).
3. A Poisson-manifold derivation showing that the empirically universal
   optimal peak ratio $\tau_{\text{peak}}/d_1 \approx 0.17$ is the
   intrinsic-dimension locality phase transition $2/d_{\text{int}}$
   (Section 3.8).
4. An evaluation in bits across a synthetic Bayes-floor problem, Banking77,
   NLU++, 100 MTEB tasks (with ablations, fairness controls, and a 78-idea
   improvement search), 29 encoders, multilingual benchmarks, images, tabular
   data, and language models, reporting negative results alongside positive
   ones (Section 5).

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

### 3.7 Exact full-grid Bayesian model averaging

Selecting a single hyperparameter tuple $(C, C_c, T, a)$ on a small validation
quarter (often 38–250 examples) incurs substantial selection regret (0.0239
bits/label on average in Section 5.3) and can choose SSLR over LR on templated
tasks where LR alone is better. Because the batched fit already produces all
$G_{\text{ref}}$ SSLR candidates and $G_{\text{LR}}$ LR candidates, exact
Bayesian model averaging (BMA) eliminates single-setting selection at zero
extra training cost. Assigning equal prior mass $1/2$ to each model family and
uniform prior $1/G_f$ within family $f$, the posterior weight of model $m$ in
family $f$ given validation labels $y_{\text{val}}$ is

$$w_{f,m} \propto \frac{1}{G_f}\,\exp\!\Bigl(\sum_{i \in \text{val}} \log p_{f,m}(y_i \mid x_i)\Bigr), \qquad
p_{\text{BMA}}(y \mid x) = \sum_{f,m} w_{f,m}\, p_{f,m}(y \mid x).$$

With no tuned temperature ($\tau = 1$), this exact mixture simultaneously
averages over neighbouring grid settings (capturing Jensen's-inequality gain
in log loss) and nests LR softly whenever validation favours LR. The same
construction extends identically to multiple reading-bank families via a
two-level factorization: each family $f$ yields its marginal log-evidence
$\log Z_f = \operatorname{logsumexp}_m(\ell_{f,m}) - \log G_f$ and
within-family BMA prediction $p_f$, and families combine with weights
$W_f = \operatorname{softmax}_f(\log Z_f)$.

### 3.8 Why $\tau_{\text{peak}} / d_1 \approx 0.17$: intrinsic-dimension locality scaling

Empirically, the geometric-mean temperature of the positive part of $c$ tracks
each task's median leave-one-out nearest-neighbour squared distance $d_1$ as
$\tau_{\text{peak}} \approx 0.17\, d_1$ across encoders whose $d_1$ varies by
an order of magnitude. A simple Poisson-manifold calculation explains this
ratio. For points locally distributed on a manifold of intrinsic dimension
$d_{\text{int}}$ under squared Euclidean distance $d = r^2$, the $k$-th
nearest neighbour's expected squared distance scales as

$$\frac{\mathbb{E}[d_{(k)}]}{\mathbb{E}[d_1]} = \frac{\Gamma(k + 2/d_{\text{int}})}{\Gamma(k)\,\Gamma(1 + 2/d_{\text{int}})} \approx k^{2/d_{\text{int}}}.$$

Writing $\alpha = \tau / d_1$ and expanding $k^{2/d_{\text{int}}} - 1 \approx
(2/d_{\text{int}})\ln k$ for $2 \ln k \ll d_{\text{int}}$, the exponential
kernel weights decay as a power law in neighbour rank:

$$\frac{w_{(k)}}{w_{(1)}} = \exp\!\Bigl(-\frac{d_{(k)} - d_1}{\tau}\Bigr) \approx k^{-\gamma}, \qquad \gamma = \frac{2}{\alpha\, d_{\text{int}}}.$$

Hence $\alpha = 2 / d_{\text{int}}$ is the exact phase transition ($\gamma = 1$)
between the local regime ($\gamma > 1$, convergent weight sum dominated by
$O(1)$–$O(10)$ neighbours) and the melted regime ($\gamma < 1$, divergent sum
$\sum_{k=1}^n k^{-\gamma} \sim n^{1-\gamma}$ spreading mass across the whole
memory). For frozen sentence embeddings ($d_{\text{int}} \approx 12$, measured
by TwoNN), $2 / d_{\text{int}} = 0.167$ (at $\alpha = 0.170$, the effective
neighbour count is $N_{\text{eff}} = 5$). The scaling also predicts how
$\tau_{\text{peak}}/d_1$ shifts when geometry or class purity changes: high
intrinsic dimension compresses the distance spread and lowers $\alpha$
(sentence-pair tasks: $d_{\text{int}} \approx 37$, observed $\alpha = 0.105$),
while lower intrinsic dimension or supervised cluster collapse raises $\alpha$
(tabular tasks: $d_{\text{int}} \approx 6$, observed $\alpha = 0.332$;
fine-tuned MiniLM: $d_{\text{int}}$ drops and cluster purity rises, observed
$\alpha = 0.362$).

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
validation and 1000 test samples. Allowing LR's regularization $C$ down to
0.03 (the low-$C$ reference) removes an earlier high-$C$ handicap on small
tasks and is the baseline for all experiments below. Over 200 task runs
(100 tasks × BGE base and MiniLM-L6-v2, split 0):

| model | BGE bits (Δ vs LR) | MiniLM bits (Δ vs LR) | 200-run Δ vs LR | better / 198 | sign $p$ |
|---|---|---|---|---|---|
| logistic regression (low-$C$, val-best) | 0.5210 | 0.6179 | — | — | — |
| logistic regression (full-grid BMA, 21 $C$) | 0.5128 ($-0.0082$) | 0.6018 ($-0.0162$) | $-0.0122 \pm 0.0030$ | 108 / 198 | 0.23 |
| SSLR reference (16 levels, shared $c$) | 0.5062 ($-0.0148$) | 0.5845 ($-0.0334$) | $-0.0241 \pm 0.0044$ | 143 / 198 | $3.2\cdot 10^{-10}$ |
| **Full-grid BMA (96 SSLR + 21 LR, $\tau=1$)** | **0.4945 ($-0.0265$)** | **0.5744 ($-0.0435$)** | **$-0.0350 \pm 0.0040$** | **149 / 198** | **$6.3\cdot 10^{-13}$** |

(Two of the 200 runs are exact ties at 0.0000 bits on single-class
*SDSEyeProtection*, leaving 198 non-tied runs.) Crucially, the BMA gain is not
merely an artifact of giving SSLR model averaging while keeping LR at a single
setting: comparing full-grid BMA (`720`) directly against full-grid LR-BMA
(`721`, averaging all 21 LR $C$ values) still yields **$-0.0228 \pm 0.0026$
bits/label** overall ($-0.0183 \pm 0.0030$ on BGE, 74/99, $p = 8.5\cdot
10^{-7}$; $-0.0273 \pm 0.0043$ on MiniLM, 77/99, $p = 2.5\cdot 10^{-8}$),
winning **151 / 198** runs ($p = 6.4\cdot 10^{-14}$) with 41 % lower standard
error than single-setting SSLR vs LR.

DerSimonian–Laird random-effects meta-analysis puts the SSLR reference gain
at $-0.0199 \pm 0.0015$ bits/label (between-task SD $0.0140$). Gains hold
across resplits (MiniLM splits 1–3: $-0.0189$, $-0.0282$, $-0.0216$; 71–74/100)
and are concentrated on topic tasks (other topics $-0.0744$, Holm $p = 0.0097$;
Wikipedia chemistry $-0.0692$, $p = 3.1\cdot 10^{-7}$), sentiment ($-0.0203$,
$p = 0.0028$), OPP115 ($-0.0241$), CUAD ($-0.0198$), and rare classes (classes
with $<10$ stored examples gain $-0.1893$ bits vs $-0.0244$ for $\ge 100$).
Calibration improves rather than degrades: ECE drops from 0.0529 (LR) to
0.0482 (SSLR), split-conformal 90 % prediction sets shrink from 1.336 to 1.311
classes, and 95th-percentile per-example bits improve by $-0.1114$. Reading 16
levels over 750 stored points adds $\approx 0.054$ ms per query on CPU ($<1\%$
of encoding cost). Sensitivity across a 100× range of backoff $a \in \{3\cdot
10^{-4}, 3\cdot 10^{-3}, 3\cdot 10^{-2}\}$ and a 4× ladder shift is flat
(0.5041–0.5080 bits on BGE).

**Failure mode and ablations.** The SSLR reference loses on templated legal
tasks whose labels turn on a single detail (*Diversity* $+0.0652$, *SCDBP/SCDD*
$+0.0159$). A full ablation on BGE (100 tasks; $\Delta = \text{ablated} -
\text{reference}$, positive = component helps) reveals a strong interaction
between the linear head and the negative surround:

| ablation (BGE, 100 tasks) | $\Delta \pm \text{SE}$ | helps on | sign $p$ |
|---|---|---|---|
| no readings (LR alone) | $+0.0148 \pm 0.0059$ | 72 / 100 | $1.3\cdot 10^{-5}$ |
| no linear part (readings + bias only) | $+0.0357 \pm 0.0076$ | 85 / 100 | $4.8\cdot 10^{-13}$ |
| no negative surround ($c \ge 0$) | $+0.0019 \pm 0.0052$ | 61 / 100 | 0.035 |
| no backoff ($a = 10^{-9}$) | $+0.0130 \pm 0.0050$ | 58 / 100 | 0.13 |
| no linear part **and** no surround ($c \ge 0$) | $+0.1108 \pm 0.0099$ | 93 / 100 | $2.7\cdot 10^{-20}$ |

Without a linear head, the negative surround saves **$+0.0751$ bits/label**
(helping on 90/100 tasks: 23/23 CUAD, 15/15 Wikipedia chemistry, 9/9
sentiment, 8/8 ContractNLI). With a linear head, $W x$ acts as a global smooth
background predictor and absorbs most of that surround, leaving $+0.0085$
(61/95) on non-Diversity tasks while on *Diversity* removing the negative
surround ($c \ge 0$) actually saves $-0.1226$ bits/label (5/5).

**Continual memory, unlearning, and streaming.** Adding the second half of a
task's training data to memory *without refitting* captures 51.7 % (median
across 100 tasks) of the full-refit gain ($0.5996 \to 0.5653$ vs $0.5149$).
Removing a forget subset from memory raises its bits ($0.239 \to 0.294$;
median $0.001 \to 0.134$) at 0.003 bits test cost (still better than full
retraining, 0.533). On a 31 743-example time-ordered stream, an ageing memory
window ($H = 500$) reaches 0.6198 bits against 0.6781 for LR ($-0.0583$),
whereas unaged memory degrades to 1.2067 under drift.

### 5.4 Full-grid BMA and the 78-idea improvement search

A systematic benchmark of 78 improvement ideas (pre-registered predictions in
`research/idea_priors.tsv`; per-idea notes in `research/idea_notes.md`,
`research/synthesis_2026-12-15.md`) produced a sharp empirical taxonomy.

**Zero-cost full-grid BMA (`idea 720`).** Averaging all 96 SSLR + 21 LR
candidates by exact validation likelihood ($\tau = 1$, Section 3.7) improves
on the single-best reference by $-0.0117 \pm 0.0045$ on BGE and $-0.0101 \pm
0.0035$ on MiniLM ($-0.0109 \pm 0.0028$ overall; 95th-percentile bits improve
by $-0.023$ BGE / $-0.061$ MiniLM). Decomposing the gain shows that posterior
mixing captures $-0.0146$ (BGE) and $-0.0212$ (MiniLM) of pure Jensen ensemble
gain across a median of 34–41 effective models, completely eliminating every
losing family against LR (*Diversity* moves from $+0.0652$ to $-0.0112$,
saving $-0.0765$; *SCDBP/SCDD* from $+0.0159$ to $-0.0006$; *ContractNLI*
from $-0.0122$ to $-0.0433$). Exact $\tau = 1$ BMA outperforms validation-tuned
combination alternatives on the same 117 candidates — including LOO Safe-Bayes
tempering ($-0.0086$ vs ref) and MLE / Dirichlet-prior EM stacking ($-0.0085$
and worse) — while a 1D Jeffreys-prior Bayesian mixture between within-family
SSLR-BMA and LR-BMA (`723`) matches it ($-0.0111$, 152/198 vs LR). Halving the
SSLR grid to $a = 0.003$ alone (`722`, 48 SSLR + 21 LR, 2× faster training)
retains $-0.0100 \pm 0.0028$ ($-0.0341$ vs LR and $-0.0220$ vs LR-BMA,
152/198 on both). Adding a leave-one-task-out empirical Bayes
prior over the 117 grid settings reaches $-0.0126 \pm 0.0028$ overall
(120/198, $p = 0.0056$; $-0.0133$ BGE, $-0.0118$ MiniLM).

**What works vs what does not (78 tested ideas, Δ vs reference):**

- *Extra information banks* provide the largest gains: a second encoder bank
  (`93`, $-0.0279$, 151/198; `269`, $-0.0243$), ColBERT-style token MaxSim
  (`270`, $-0.0107$, 119/198), character 3–5-grams (`95`, $-0.0102$, 117/198),
  shrunk whitening (`278`, $-0.0092$; $-0.0132$ on BGE and $-0.251$ on BGE
  Diversity), and transductive label spreading (`234`, $-0.0070$, 124/198).
- *Steadier selection and using all labelled data* consistently win: full-grid
  BMA (`720`, $-0.0109$), stacking (`69`, $-0.0093$), 4-fold CV (`141`,
  $-0.0055$), Monte Carlo CV (`142`, $-0.0043$), nested LR (`61`, $-0.0027$),
  validation-in-memory (`1330`, $-0.0100$ BGE), and refitting on stored +
  validation (`1320`, $-0.0205$ BGE, 74/100).
- *What consistently fails:* all **nine** per-query or per-task gates on $c$
  (`29`, `30`, `31`, `63`, `65`, `104`, `105`, `186`, `187` — every one loses);
  all memory-cleaning or compression schemes (`221` prototypes $+0.0095$, `223`
  Wilson editing $+0.0141$, `224` learned example weights $+0.0315$); all
  backoff variants (`101`, `102`, `112`); population priors on $c$ (`22`, `23`,
  `25`); local adaptive bandwidths (`2`, `3`, `4`, `89`); and post-hoc
  validation tuning (`293` temperature scaling $+0.0232$ and `122` finer $C$
  grid $+0.0095$, both verified to improve validation while hurting test).

**Complementarity of winning banks.** On BGE, shrunk whitening (`278`) is
strongly negatively correlated with the other banks ($r = -0.29$ to $-0.66$),
and label spreading (`234`) is nearly orthogonal to MaxSim ($r = +0.09$) and
character $n$-grams ($r = +0.12$). Simply concatenating MiniLM into BGE's LR
(`269`) loses $+0.0171 \pm 0.0048$ against `93` on BGE ($+0.132$ on Diversity).
By contrast, honest validation selection over the seven single-bank models
$\{0, 93, 269, 95, 270, 234, 278\}$ already gains **$-0.0278 \pm 0.0070$ on
BGE** (69/95, $p = 1.2\cdot 10^{-5}$; $-0.0426$ vs LR) and **$-0.0698 \pm
0.0104$ on MiniLM** (82/96, $p = 7.2\cdot 10^{-13}$; $-0.1032$ vs LR) —
$-0.0488$ overall, turning *Diversity* into $-0.286$ (BGE) and $-0.250$
(MiniLM). Per-bank penalties and multi-bank full-grid BMA (`503`–`506`) are
implemented to test joint combinations on top of this portfolio.

### 5.5 Generality: 29 encoders, multilingual, non-text domains, and language models

- **Universality of $\tau_{\text{peak}} / d_1 \approx 0.17$:** Across all 19
  frozen text encoders (monolingual, multilingual, fp16/int8 quantized, MRL,
  SimCSE, SetFit, chunked, instruction-prompted) spanning an 11× range in
  median $d_1$ ($0.094$–$1.011$), median $\tau_{\text{peak}}/d_1$ stays in
  $[0.151, 0.228]$. Frozen image embeddings (*beans*, *CIFAR-10*,
  *CIFAR-100-coarse*, *Fashion-MNIST*) beat LR on **4/4** ($\Delta = -0.0354$)
  at $\tau_{\text{peak}}/d_1 = 0.197$. Tabular tasks beat LR on **5/7**
  ($\Delta = -0.1649$; *letter* $-0.574$, *vowel* $-0.546$) at
  $\tau_{\text{peak}}/d_1 = 0.332$ ($d_{\text{int}} \approx 6$). Even after
  supervised fine-tuning (`minilm_ft`), readings beat both the fine-tuned
  classifier head ($0.5727$ vs $0.5830$, $\Delta = -0.0103$) and frozen MiniLM,
  with $\tau_{\text{peak}}/d_1$ doubling to $0.362$ as cluster purity rises.
- **30 held-out LegalBench tasks:** On 30 unseen LegalBench tasks (`new`),
  MiniLM SSLR wins 22/30 ($-0.0048$, $p = 0.016$) while BGE is $+0.0065$
  (15/30, driven by templated tasks such as *PROA* and *SCDBPVerification*). A
  pre-registered task-feature predictor trained on the 100 dev tasks failed to
  rank these 30 pure-legal tasks ($\rho = +0.018$ BGE, $+0.201$ MiniLM),
  reinforcing validation-likelihood BMA over hand-crafted gates.
- **Multilingual (43 tasks, 8 languages, 7 encoders):** SSLR beats LR on every
  multilingual encoder (BGE-M3 $-0.0414$, 37/43; mE5-large $-0.0322$, 32/43;
  LaBSE $-0.0525$, 35/43). On parallel tasks (BGE-M3), pooling all 8 languages
  into memory gains $-0.0402$ (22/24), adding per-language mean centring gains
  **$-0.0821$ (24/24, $p = 1.2\cdot 10^{-7}$)**, and zero-shot cross-lingual
  readings beat zero-shot LR on 21/21 ($-0.0711$). Adding LLM-translated
  English readings as a second bank next to BGE-M3 (`419`) beats BGE-M3 alone
  by **$-0.220 \pm 0.043$ (8/8)** and beats translate-test alone (`413`) by
  $-0.064$ (8/8).
- **Language models (`xp/knnlm`, `xp/tinylm`):** On GPT-2 small with 200k
  stored tokens, signed multi-scale kNN-LM (`361`) beats standard single-scale
  kNN-LM ($\tau = 0.17\, d_1$) by **$-0.0550$ bits/token** on legal text
  ($4.6042$ vs $4.6592$, base LM $4.7790$) and **$-0.0338$** on WikiText
  ($4.9499$ vs $4.9837$, base LM $5.0324$); restricting $c \ge 0$ (`363`)
  collapses back to $4.7680$ / $4.9903$, again showing that the negative
  surround is decisive without a learned linear head. In from-scratch tiny LMs,
  multi-temperature MoE routing (`378`) gains **$-0.0506$ bpc** over
  single-temperature routing ($1.4555$ vs $1.5061$), and multi-temperature
  attention (`365`, $1.5031$ vs $1.5121$ base) preserves associative recall
  ($0.9965$ vs $0.9995$) where Differential Transformer attention (`366`,
  $1.4924$ bpc) collapses recall to $0.1135$.
- **Comparison with zero-shot / few-shot 35B LLM:** Calibrated Qwen4-35B-A3B
  scores 1.061 bits zero-shot (`335`, beats SSLR on 6/100) and 0.727 bits
  few-shot (`336`, 15/100) against 0.506 for SSLR on the same 150-row test
  subsets.

## 6. Discussion and open questions

The extended evidence resolves the three open questions from the earlier draft
and clarifies where contrastive multi-scale readings pay off:

1. **Why the negative surround helped strongly in standalone models but mildly
   inside SSLR.** The BGE ablations (`3100`–`3112`) and kNN-LM experiments
   (`361` vs `363`) give the same answer: without a linear head, a signed
   centre–surround ladder saves 0.05–0.08 bits by subtracting the broad
   background distribution. Inside SSLR, $W x$ already supplies a smooth global
   predictor, so the surround's marginal gain is modest on average and can
   over-extrapolate on templated tasks (*Diversity*).
2. **Why local gates and memory curation fail.** Nine separate query- or
   task-level gates on $c$ and three memory-cleaning schemes all lost: on small
   datasets, extra gating parameters over-fit validation, while boundary and
   rare-class examples removed by editing are precisely where readings gain
   most.
3. **Why exact full-grid BMA fixes the fragility.** The single-setting SSLR
   reference suffered 0.0239 bits of selection regret and lost on templated
   legal families. Exact BMA over the already-fitted SSLR + LR grid eliminates
   both problems at zero training cost, removing every losing family and
   lifting the 200-run gain over LR to $-0.0350$ bits/label.
4. **Why $\tau_{\text{peak}} / d_1 \approx 0.17$ is universal across frozen
   encoders.** It is the $2 / d_{\text{int}}$ locality phase transition of a
   Gaussian kernel on a manifold of intrinsic dimension $d_{\text{int}} \approx
   12$, shifting predictably with $d_{\text{int}}$ and cluster purity on
   tabular, sentence-pair, and fine-tuned representations.

Open directions: running the per-bank and multi-bank BMA combinations
(`500`–`506`) stacked with full-data refitting (`1320`), tightening two-part
MDL bit accounting for stored labels and model grids, and extending the method
to continuous signal prediction.

## Reproducibility

Code and raw outputs are in `proto/` and `proto/results/`; the commands are
listed in `ContrastiveSoftmax.md` §8. The longer account of every experiment,
including the ones summarized here, is in `ContrastiveSoftmax.md` §5–6.
