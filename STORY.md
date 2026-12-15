# The story of contmus: from contrastive softmax to scale-space logistic regression

*A plain-language introduction to linear regression, logistic regression, and softmax; how this project started with contrastive multi-scale softmax; how empirical evidence shifted its focus to BGE, MiniLM, and scale-space logistic regression; and what that shift means for explainability to a common person.*

---

## 1. A gentle primer: linear regression vs. logistic regression

Before diving into the story of this repository, it helps to clear up a classic source of confusion: **linear regression** and **logistic regression** sound almost identical, and they even start from the exact same formula—yet they solve completely different problems.

### Linear regression: predicting "how much?"
Suppose you want to predict a continuous number—a house's price, tomorrow's temperature, or how many minutes a delivery will take. **Linear regression** multiplies each input feature by a weight and adds them up:

$$\text{prediction} = b + w_1 x_1 + w_2 x_2 + \dots + w_d x_d$$

Geometrically, this draws a straight line (or flat plane) through the data. It has two defining traits:
- **Its output is unbounded:** it can predict $50,000, $5,000,000, or −$200,000.
- **It is judged by distance (squared error):** being off by $10 is four times worse than being off by $5.

### Why linear regression breaks for "which category?"
Now suppose you instead want to predict a **probability**—for example, *"What is the chance this customer email is about a stolen credit card?"*

If you try to use a straight line directly:
1. **The numbers spill out of bounds.** A strong signal pushes the straight line above 100% (say, 145%), and a weak signal pushes it below 0% (−30%), which makes no sense as a probability.
2. **Every extra bit of evidence has the wrong effect at the extremes.** Going from "1 clue" to "2 clues" should move your belief a lot (say, 50% → 80%). Going from "20 clues" to "21 clues" should barely nudge it (99.9% → 99.95%), not shoot past 100%.
3. **Squared error is too gentle on overconfident mistakes.** In probability prediction, saying *"I am 99.99% sure it's not fraud"* when it actually *is* fraud is a catastrophic failure—not merely "1.0 instead of 0.0."

### Logistic regression: turning a straight-line score into an honest probability
**Logistic regression** fixes all three problems with one elegant trick. It still computes the exact same straight-line score first:

$$z = b + w_1 x_1 + w_2 x_2 + \dots + w_d x_d$$

Think of $z$ not as a probability, but as **evidence points** (technically, *log-odds*):
- $z = 0$ means completely on the fence (50% / 50%).
- Positive $z$ tilts toward "yes"; negative $z$ tilts toward "no."

Then logistic regression bends $z$ through a smooth S-shaped curve—the **logistic (sigmoid) function**—so that any score from $-\infty$ to $+\infty$ lands cleanly between 0% and 100%:

$$p(\text{yes} \mid x) = \frac{1}{1 + e^{-z}}$$

| Feature | Linear regression | Logistic regression |
|---|---|---|
| **Question answered** | "How much?" (a number) | "How likely?" (a probability / category) |
| **Output range** | $-\infty$ to $+\infty$ | Strictly between 0% and 100% |
| **Internal formula** | Straight line: $b + w^\top x$ | Same straight line $z = b + w^\top x$, bent through an S-curve (or softmax) |
| **How errors are scored** | Distance (squared error) | **Surprise in bits** ($-\log_2 p$ of the true answer): confident mistakes are penalized heavily |

And what if there are **more than two categories**—say, 77 banking intents? You compute one straight-line score $z_k = b_k + w_k^\top x$ for each category $k$, and pass all 77 scores through **softmax**, the multi-choice cousin of the S-curve:

$$p(\text{category } k \mid x) = \frac{e^{z_k}}{e^{z_1} + e^{z_2} + \dots + e^{z_{77}}}$$

Every probability is positive, they all add up to 100%, and the category with the highest straight-line score gets the largest share. Crucially, even though probabilities curve smoothly, **the dividing line where two categories tie (50/50) is still a flat straight cut**—which is why logistic regression is still called a *linear classifier*.

---

## 2. Softmax vs. logistic regression: the everyday intuition and hidden subtleties

Once you see that multi-class logistic regression *uses* softmax at its output, a natural question pops up: **why does this project keep comparing "softmax" against "logistic regression" as if they were two rival methods?**

The subtlety is that **softmax is a general-purpose recipe for turning a list of numbers into weights that sum to 100%**, and you can aim it at **two completely different lists**:

### 1. Aiming softmax at *categories* ("judging by a general rule")
This is **logistic regression**. Imagine a judge with one general checklist per category: *"add points for words about cards, subtract points for words about mortgages."* The judge scores each of the 77 categories and runs softmax across those 77 scores to turn them into probabilities. Once the checklist weights are learned, the judge throws away all past cases.

### 2. Aiming softmax at *past examples* ("reasoning by precedent")
This is the **key–value softmax** at the heart of `contmus`. Instead of writing a general checklist, keep a filing cabinet of every past case you have ever seen (with its true outcome attached). When a new case arrives:
1. Measure how similar it is to every file in the cabinet.
2. Run **softmax across the files in the cabinet**, turning similarities into voting weights (very close files get most of the vote; distant files get essentially zero).
3. Tally the weighted votes of those files to get the probability of each category.

Think of this as **case law** rather than statute law: instead of applying one global formula, you look up the closest precedents and see how they turned out.

### Four subtleties that make the relationship surprisingly rich

1. **The zoom dial (temperature $\tau$).**
   When softmax votes over past files, you have a zoom knob called **temperature**:
   - **Cold (low $\tau$):** zoom all the way in. Only the 1–3 closest files get a real vote. Great for sharp local details, risky if one nearby file is an oddball or mislabeled.
   - **Warm (high $\tau$):** zoom way out. Hundreds of loosely related files share the vote. Calm and stable—it tells you *"what usually happens in this general neighborhood"*—but blurry on fine distinctions.
   
   There is no single zoom level that is always right, which is why this project reads the *same* filing cabinet at several zoom levels at once.

2. **Contrast ("what makes this exact spot unusual?").**
   In photography, **unsharp masking** takes a sharp image and subtracts a blurred copy of it so that edges and local details pop out. *Contrastive multi-scale softmax* does the same thing with your filing cabinet: compare what the **close precedents** say against what the **broader neighborhood** says. If a common category dominates the broad neighborhood, subtracting a bit of that blurred background lets a genuine local pocket of a rarer category stand out sharply.

3. **Straight fences vs. local islands.**
   - **Logistic regression** draws **one flat fence** for each category. That is a superpower when a rule cuts cleanly across the whole space (for example, when a single sentence mentions *both* "cancel card" and "exchange rates" at once, or when two legal contracts are 98% identical boilerplate and only one subtle word flips the label).
   - **Precedent softmax** builds **curved local islands** around stored examples. That is a superpower when a single category naturally splits into several separate sub-topics, or when a rare category only has 3–5 examples on file (not enough to aim a flat fence reliably in 768 dimensions, but plenty to recognize a new case sitting right next to them).

4. **The hidden twist:** if your filing cabinet contained just **one** representative file per category, precedent softmax and logistic regression would collapse into the **exact same straight-fence math** (Section 5 shows why). They diverge only because real cabinets store *many* examples per category—and the main breakthrough of this project was realizing you don't have to choose between the judge's checklist and the precedent cabinet. You can put both in the same room.

---

## 3. Where the project started: Contrastive Multi-Scale Softmax ("the formalizer")

The project began in early December 2026 with an explicit design vision laid out in [DESIGN.md](DESIGN.md), [ContrastiveSoftmax.md](ContrastiveSoftmax.md), [RulesToCode.md](RulesToCode.md), and [LUTNetworks.md](LUTNetworks.md): **find small, explicit, reviewable, data-efficient predictors scored strictly in bits**, keeping neural networks on the untrusted side (as hypothesis proposers or frozen perception front-ends).

The core mechanism was **contrastive multi-scale softmax (`contmus`)**:

- Store a small key–value context table whose values are **counted outcome statistics** rather than opaque gradient-trained weights.
- Read the **exact same table** at multiple softmax temperatures: a low temperature (*sharp*, capturing what is specific to the local context) and a high temperature (*blurred*, capturing what the surrounding neighborhood generally does).
- Combine the readings contrastively in log-probability space:

$$\log p(y \mid x) = (1 + m(x)) \log p_{\text{low}}(y \mid x) - m(x) \log p_{\text{high}}(y \mid x) - \log Z(x)$$

Conceptually, this acted like unsharp masking in feature space—or, in the framing of [RulesToCode.md](RulesToCode.md), a differentiable fuzzy rule base with built-in **defaults** (the blurred neighborhood) and **exceptions** (the sharp deviation), with a planned path to harden crisp regions into verifiable `if/else` code.

---

## 4. How the shift happened: following the empirical signal

The move from standalone contrastive context tables to **BGE, MiniLM, and scale-space logistic regression (SSLR)** was not a sudden change of theme; it happened in five consecutive empirical steps over a single week (December 3–15, 2026):

### Step 1: Synthetic data didn't need the contrast (Dec 3–8)
On the initial 8-dimensional synthetic classification benchmark ([ContrastiveSoftmax.md §5–5d](ContrastiveSoftmax.md)), soft key–value models beat a small neural network on data efficiency between 300 and 10,000 samples. However, the multi-scale/contrastive piece added very little—even on `varscale`, a problem constructed specifically to have varying local densities. Learning the per-dimension metric mattered far more than multiple temperatures, and hardening the contrastive models back to crisp nearest-key rules broke them badly.

### Step 2: Real text embeddings on Banking77 — the first real win (Dec 8–9)
To test the method on real data under the "frozen perception front-end" boundary of [DESIGN.md §6b](DESIGN.md), the project moved to **Banking77** (77 customer-service intents) using two standard frozen sentence encoders: **BGE** (`bge-base-en-v1.5`, 768 dims, stronger) and **MiniLM** (`all-MiniLM-L6-v2`, 384 dims, smaller and weaker).

- **Breakthrough:** For the first time, contrastive multi-scale reading clearly paid off. On full Banking77, reading all stored training samples across a **signed 16-temperature ladder** in log space (positive around a peak scale, negative on the wide surround) beat a single temperature by 0.05–0.085 bits/label and nearly matched logistic regression (0.350 vs. 0.347 bits on BGE; [ContrastiveSoftmax.md §5e](ContrastiveSoftmax.md)).
- **Simplification:** Training a 768-parameter diagonal metric over dense embeddings overfit on small sets (10 examples/class), so the stored-sample model settled on **fixed cosine distance**.

### Step 3: Hitting a wall on multi-label NLU++ (Dec 9)
On **NLU++** (multi-label banking and hotels intents, where each utterance can carry zero, one, or several intents at once), the signed 16-level ladder remained the best *stored-sample* model—but plain **logistic regression beat it by 0.8–2.0 bits per utterance** ([ContrastiveSoftmax.md §5f](ContrastiveSoftmax.md)). Reading overall neighbors could not match learning a separate linear boundary per intent.

### Step 4: Fusing the two — Scale-Space Logistic Regression (Dec 10)
Rather than competing with logistic regression, [proto/sslr.py](proto/sslr.py) placed the 16-temperature readings directly inside logistic regression's logits:

$$z_k(x) = b_k + w_k^\top x + \sum_{j=1}^{16} c_j \log p_{kj}(x)$$

Immediately, SSLR **beat logistic regression** by ~0.5 bits/utterance on NLU++ mid and set a new best on Banking77 (0.309 vs. 0.342 for LR; [ContrastiveSoftmax.md §5g](ContrastiveSoftmax.md)).

### Step 5: 100 MTEB tasks, MiniLM screening BGE, and the 78-idea search (Dec 11–15)
- **Scaling the benchmark:** Because Banking77 is part of MTEB, evaluation expanded to **100 English MTEB classification tasks** (36 general + 64 LegalBench) on BGE and MiniLM ([research/mteb_report.md](research/mteb_report.md)). With regularization $C$ allowed down to 0.03, SSLR beat LR on 143/200 runs (−0.0241 bits/label).
- **Why BGE and MiniLM became the workhorse duo:** Originally every improvement idea ran on both encoders (200 runs). Starting December 13 ([research/screening.md](research/screening.md)), BGE on shared CPUs became a ~25-day bottleneck while MiniLM ran quickly on GPU and produced larger effect sizes (a weaker base encoder leaves more for memory readings to fix). MiniLM became the fast **screening gate** that decided which ideas earned a full BGE run. *(Later generality experiments in [research/paper.md §5.5](research/paper.md) expanded far beyond those two—covering 29 encoders, multilingual tasks, images, tabular datasets, and GPT-2 kNN-LM / TinyLM—but BGE and MiniLM remained the primary testbed.)*
- **What the search and ablations revealed:** Across 78 tested ideas ([research/idea_trials.md](research/idea_trials.md), [research/synthesis_2026-12-15.md](research/synthesis_2026-12-15.md)):
  - **Without a linear head** (standalone readings or GPT-2 kNN-LM), the negative surround is decisive (+0.0751 bits/label on 90/100 BGE tasks; −0.055 bits/token in legal kNN-LM).
  - **Inside SSLR**, the linear head $W x$ absorbs most of that smooth global surround. The largest further gains came instead from **additional information banks** (second encoder, character $n$-grams, token MaxSim, transductive label spreading, shrunk whitening) and **exact full-grid Bayesian Model Averaging (BMA)** over all 96 SSLR + 21 LR grid models (`idea 720`), which gained another −0.0109 bits/label at zero extra compute (−0.0350 vs. LR overall) and eliminated every losing task family.

---

## 5. Under the hood: the exact mathematical analogy and difference

Building on the intuition of Section 2, here is the precise mathematical relationship between the two uses of softmax in [proto/sslr.py](proto/sslr.py) and [research/paper.md](research/paper.md):

1. **Output softmax (over classes):**
   $$p(y = k \mid x) = \frac{e^{z_k}}{\sum_{c=1}^{C} e^{z_c}}$$
   *(For multi-label yes/no outcomes, each class uses the logistic sigmoid $\sigma(z_k) = 1 / (1 + e^{-z_k})$.)*
2. **Memory / key–value softmax (over stored examples):**
   $$p(y = k \mid x; \tau) = \frac{\sum_i e^{-d(x, x_i)/\tau}\, y_{ik} + a\,\pi_k}{\sum_i e^{-d(x, x_i)/\tau} + a}$$

### 5.1 The analogy: where they are mathematically the same family

1. **Same dot-product algebra on unit embeddings.**
   In [proto/sslr.py](proto/sslr.py), embeddings are unit-normalized ($\|x\| = \|x_i\| = 1$), so squared Euclidean distance is $d(x, x_i) = 2 - 2\,x^\top x_i$. The key–value softmax weight is therefore:
   $$w_i(x; \tau) \propto \exp\!\left(-\frac{2 - 2\,x^\top x_i}{\tau}\right) \propto \exp\!\left(\left(\frac{2}{\tau} x_i\right)^\top x\right)$$
   Each stored example $x_i$ acts like a weight vector $\frac{2}{\tau} x_i$ taking a dot product with $x$—the exact same inner product as logistic regression's $w_k^\top x$.

2. **Exact coincidence in the one-prototype-per-class limit.**
   If there is only **one key $k_c$ per class** (with a one-hot label and backoff $a = 0$), the key–value softmax simplifies to:
   $$p(y = c \mid x) = \frac{\exp\!\left(\frac{2}{\tau} k_c^\top x\right)}{\sum_{c'} \exp\!\left(\frac{2}{\tau} k_{c'}^\top x\right)}$$
   This is **literally multinomial logistic regression** with weights $w_c = \frac{2}{\tau} k_c$ (and bias $b_c = -\|k_c\|^2/\tau$ if keys are not unit-normalized).

3. **Contrastive multi-scale softmax is itself a log-linear (output-softmax) model.**
   Mixing readings across temperatures in log-probability space ([research/paper.md §3.3](research/paper.md)):
   $$\log p(y = k \mid x) = \sum_{j=1}^{L} c_j \log p(y = k \mid x; \tau_j) - \log Z(x)$$
   applies an **output softmax** to logits that are a linear combination of the scale readings. So contrastive softmax is structurally a logistic-style combiner—just operating on neighborhood log-probabilities rather than raw coordinates $x$.

4. **Shared proper scoring objective.**
   Both models are trained and evaluated in **bits per label** ($-\log_2 p(y \mid x)$), rewarding well-calibrated probabilities rather than just classification accuracy.

### 5.2 The differences: why they behave so differently in practice

The mathematical crux of the difference is simple:

- **Logistic regression** puts one linear score *inside* a single exponential per class: $\exp(b_k + w_k^\top x)$.
- **Key–value softmax** takes a **sum of exponentials** *per class*: $\sum_{i:\, y_i = k} \exp(-d(x, x_i)/\tau)$, which behaves as a local mixture / kernel density ratio rather than a single flat hyperplane.

That single structural difference drives every practical contrast observed across the experiments:

| Dimension | Logistic Regression (LR) | Key–Value / Contrastive Softmax (`contmus`) |
|---|---|---|
| **What the softmax sums over** | The **$C$ classes**: $\text{softmax}_k(b_k + w_k^\top x)$. | The **$N$ stored examples** (or $K$ keys): $w_i \propto e^{-d(x, x_i)/\tau}$, then aggregated by class. |
| **Decision boundary** | **Global & linear.** One flat hyperplane per class. Struggles when a class occupies multiple disconnected clusters. | **Local & nonlinear.** Summing exponentials across examples of class $k$ lets a single class have many curved, separate islands. |
| **How parameters are obtained** | **Parametric & discriminative:** fits $C \times D$ weights $(W, b)$ globally; discards training examples after fitting. | **Non-parametric & counted:** keeps training examples (or keys) and *counts* labels; fits only scale/mix parameters $(\tau, c, a)$. |
| **Meaning of scale / regularization** | Regularization $C$ shrinks $\|w_k\|$, controlling *global* confidence/slope of the linear boundary. | Temperature $\tau$ sets a *spatial radius* in embedding space ($\tau_{\text{peak}} \approx 0.17\,d_1$ is the $2/d_{\text{int}}$ locality phase transition, reading ~5 effective neighbors). Signed weights $c_j$ perform local background subtraction. |
| **Rare classes (<10 examples)** | Weak: too few points to orient a 768-D hyperplane, so L2 regularization shrinks $w_k \to 0$. | Strong: 2–3 nearby examples immediately create a reliable local pocket ([research/paper.md §5.3](research/paper.md): −0.189 bits on classes with <10 examples vs. −0.024 for $\ge 100$). |
| **Multi-label superpositions (NLU++)** | Strong: learns an independent direction $w_k$ per intent, easily detecting 2–3 co-occurring intents in one utterance. | Weak: searches for past utterances close *overall*, rarely finding the exact same combination of intents. |
| **Templated texts (LegalBench *Diversity*)** | Strong: weights the subtle embedding dimension encoding the single decisive legal clause, ignoring boilerplate. | Weak: shared boilerplate makes opposite-label documents sit almost on top of each other in cosine distance. |
| **Adding / forgetting data** | Requires retraining $W$. | Immediate: append examples to memory (continual learning) or remove them (unlearning) with zero refitting. |

### 5.3 How Scale-Space Logistic Regression (SSLR) unifies them

SSLR ([proto/sslr.py](proto/sslr.py), [research/paper.md §3.6](research/paper.md)) combines both in logit space:

$$z_k(x) = \underbrace{b_k + w_k^\top x}_{\text{global linear LR}} \;+\; \underbrace{\sum_{j=1}^{16} c_j \log p(y = k \mid x; \tau_j)}_{\text{local multi-scale key–value softmax}}$$

- **Exact nesting:** $c = 0$ gives plain logistic regression; $W = b = 0$ (with $\sum c_j = 1$) gives pure contrastive multi-scale softmax.
- **Product-of-experts / prior + correction:** Exponentiating through the output softmax turns the logit sum into a product of probabilities:
  $$p_{\text{SSLR}}(y = k \mid x) \propto \underbrace{\left[\prod_{j=1}^{16} p(y = k \mid x; \tau_j)^{c_j}\right]}_{\text{local precedent prior}} \cdot \underbrace{\exp(b_k + w_k^\top x)}_{\text{global discriminative correction}}$$
  Because $c$ is regularized toward $\sum c_j = 1$ while $(W, b)$ are regularized toward $0$, the model starts from the local precedent reading and lets the linear hyperplane learn only the global residual that neighborhoods miss.
- **Why the ablations are so revealing ([research/paper.md §5.3](research/paper.md)):**
  - Without $W x$, removing the negative surround ($c \ge 0$) costs **+0.0751 bits/label** (hurting 90/100 BGE tasks), because subtracting a broad scale is the only way to remove smooth background bias.
  - With $W x$ present, removing the negative surround costs only **+0.0019 bits/label** on average (and *helps* by −0.1226 bits on *Diversity*), because $W x$ itself acts as the smooth global background predictor—leaving the sharp/medium key–value readings to supply the local, nonlinear, rare-class structure that a flat hyperplane cannot express.

---

## 6. Does this shift keep things explainable to a common person?

**Short answer: Partially at the metaphor level, but mostly no in the original "simple reviewable rules" sense.**

### What *is* still explainable to a common person
- **The high-level intuition stays plain:** *"The system combines a general scoring rule with looking up the ~5 closest past examples and checking how they were decided."*
- **Case-based attribution and editing:** Unlike a fine-tuned neural net, the memory stores real labeled examples. At the universal optimal temperature ($\tau_{\text{peak}} \approx 0.17\,d_1$), a query effectively relies on about **5 neighbors** ([research/paper.md §3.8](research/paper.md)). You can show a user which concrete past examples drove the memory reading, add new cases without retraining (capturing ~52% of a full refit's gain), or delete a case to unlearn it ([research/paper.md §5.3](research/paper.md)).
- **Honest probabilities:** Calibration improves over plain LR (lower ECE, tighter conformal prediction sets), so the confidence reported to a user is more trustworthy.

### Where explainability to a common person was lost
1. **Frozen dense embeddings (BGE / MiniLM) are opaque black boxes.**
   [DESIGN.md §6b](DESIGN.md) warned explicitly at the start: *"4. Dense continuous embeddings: usable, but the downstream program becomes hard to read; avoid as the default."* Likewise, [RulesToCode.md §4b](RulesToCode.md) noted that dense embedding dimensions have no names. You can show a layperson *which* past documents BGE judged similar, but you cannot explain *why* BGE placed two texts at cosine distance 0.08.
2. **A $C \times 768$ logistic regression matrix ($W x$) is unreadable.**
   The original design aimed for short rules over named properties (*"if high fever and age > 65..."*). A linear boundary in 768-dimensional embedding space is mathematically simple, not human-readable.
3. **Signed multi-scale subtraction and BMA add opaque layers.**
   - Subtracting a wide neighborhood in log-probability space (`+1.3 × close − 0.3 × broad`) can extrapolate away from what the nearest examples actually show, which is harder for a layperson to follow than a plain vote of similar cases.
   - The strongest current variants—**exact full-grid BMA averaging 117 models** (`96 SSLR + 21 LR`) or **multi-bank portfolios** combining two encoders, character $n$-grams, ColBERT token MaxSim, graph label spreading, and whitened embeddings ([research/synthesis_2026-12-15.md](research/synthesis_2026-12-15.md))—are effective statistical ensembles, not short reviewable rule programs.
4. **The "rules to code" half was never built.**
   Hardening soft contexts into crisp `if/else` rules failed on the contrastive prototype, and the DSL, named-concept boundary, and proof certificates of [DESIGN.md](DESIGN.md) remain unimplemented ([README.md](README.md)).

### The bottom line
Following the evidence turned `contmus` into a genuinely strong, lightweight, case-assisted probabilistic classifier over frozen embeddings—far more transparent, calibrated, and editable than fine-tuning a transformer or prompting a 35B LLM, but **no longer a common-person explainable rule base**. Recovering the original explainability goal would mean returning to the boundary proposed in [DESIGN.md §6b](DESIGN.md) and [RulesToCode.md §4b](RulesToCode.md): replacing dense BGE/MiniLM coordinates with **named concepts or sparse human-checked attributes**, and using bits to report the exact "explainability tax" between the readable rule model and the multi-bank SSLR+BMA ceiling.
