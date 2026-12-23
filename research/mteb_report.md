# Scale-space logistic regression on MTEB: results so far

Original report dated 2026-12-11. The [December 21 follow-up](#encoder-alignment-and-classification) covers the current classifier and the separate retrieval experiment.

## Summary

Adding a multi-temperature reading of the stored examples to logistic regression lowers test code length on 100 MTEB classification tasks. The gain is 3.5 % with BGE embeddings (better on 78/100 tasks) and 5.5 % with MiniLM (72/100). It is not a calibration effect, and it beats a plain kNN probability mixture. The 16 learned level weights collapse to one main temperature at about 0.17 × the median nearest-neighbour distance. That suggests replacing the ladder with an adaptive temperature; that test is running.

## Setup

The model is logistic regression whose logits also read the stored training examples at several temperatures:

```math
z_k(x) = b_k + w_k \cdot x + \sum_j c_j \log p_{kj}(x), \qquad p_{kj}(x) = \frac{\sum_i e^{-d(x,x_i)/\tau_j} y_{ik} + a\,\pi_k}{\sum_i e^{-d(x,x_i)/\tau_j} + a}
```

- **Distance and levels:** d = 2 − 2 cos on unit embeddings. There are 16 temperatures τ from 0.005 to 0.905 in half-octave steps. The backoff a is a small pull towards the class prior π.
- **Level weights c:** one signed vector shared by all classes. It is penalized towards Σc = 1 and, more mildly, towards Σ|c| = 1.25 or 1.5.
- **Data:** 100 English MTEB classification tasks, 36 general and 64 LegalBench. Each has at most 750 stored, 250 validation and 1000 test examples.
- **Encoders:** BGE base (main) and all-MiniLM-L6-v2 (second, weaker), both frozen. The classifier sits on top of the embeddings; the encoders' own attention is unchanged.
- **Splits and selection:** BGE uses the original split plus 3 reshuffles. C, C_c, the size target, the backoff and τ are chosen on the validation quarter.
- **Metric:** test code length in bits per label (log loss in bits); lower is better.

Code: `proto/sslr.py` (`--low-c`, `--extra`, `--split`), `proto/mteb_sweep.py`, `proto/mteb_extra_summary.py`.

## Main result

With C allowed down to 0.03 for the linear part, the 16-level model beats logistic regression on both encoders.

| Encoder | LR bits/label | 16 levels bits/label | Δ | Better than LR | Sign test p | Accuracy LR → 16 levels |
| --- | --- | --- | --- | --- | --- | --- |
| BGE, 4 splits | 0.5228 | 0.5045 | −0.0183 (−3.5 %) | 78/100 tasks, 289/400 pairs | 1.6·10⁻⁸ | 85.5 % → 85.9 % |
| MiniLM, 1 split | 0.6178 | 0.5837 | −0.0341 (−5.5 %) | 72/100 tasks | 6.9·10⁻⁶ | 82.7 % → 83.5 % |

An earlier run limited the readings model to C ≥ 10, and that understated the gain. It gave −0.010 bits on BGE and no gain on MiniLM (+0.005, 52/100). The losses were on tasks where LR itself wanted C < 10.

Results: `proto/results/results_sslr_mteb_lowc_bge.txt`, `results_sslr_mteb_lowc_minilm.txt`.

## Controls

The gain survives every control tried. These rows are from the BGE sweep over 400 task × split pairs, which still had C ≥ 10 for the readings model (`proto/results/results_sslr_mteb_extra.txt`).

| Model | Δ vs LR, bits/label | Better than LR |
| --- | --- | --- |
| LR + 16 levels, shared c | −0.0100 | 73/100 tasks |
| LR + 8 levels, shared c | −0.0069 | 68/100 tasks |
| LR + 4 levels, shared c | −0.0085 | 68/100 tasks |
| LR + kNN probability mixture | −0.0039 | 46/100 tasks |
| LR + temperature scaling | +0.0457 | 37/100 tasks |
| Validation gate: LR or 16 levels | −0.0136 | 68/100 tasks |

- **Not calibration:** temperature scaling fitted on the small validation sets over-fits and loses. 16 levels beat it on 272/400 pairs.
- **Not plain neighbour mixing:** 16 levels beat the mixture p = (1 − α) p_LR + α p_kNN on 273/400 pairs.
- **The full ladder helps a little:** 16 levels beat 8 levels on 230/400 pairs and 4 levels on 253/400.
- **Replicates across splits:** the per-task gain on split 0 correlates with the mean over the other 3 splits (Spearman ρ = 0.63 in the C ≥ 0.03 run).
- **The gate is no longer needed** once C goes down to 0.03: always using 16 levels is as good.

## Where it wins and where it loses

The method pays off where similar texts tend to share a label, as in topic and domain classification. It fails on small templated legal tasks whose label turns on one detail.

BGE, C down to 0.03, 100 tasks × 4 splits, Δ = LR + 16 levels − LR:

| Task family | Δ bits/label | Pairs better than LR |
| --- | --- | --- |
| topic: other (Arxiv, News, DBpedia, TweetTopic, Yahoo, Patent) | −0.053 | 21/24 |
| topic: Wikipedia chemistry | −0.053 | 56/60 |
| legal: other | −0.031 | 25/36 |
| sentiment / emotion | −0.025 | 33/36 |
| legal: OPP115 | −0.021 | 15/20 |
| legal: CUAD | −0.016 | 66/92 |
| legal: LearnedHands | −0.013 | 32/40 |
| toxicity | −0.009 | 11/16 |
| other | −0.005 | 6/8 |
| legal: SCDBP / SCDD | +0.002 | 5/16 |
| legal: ContractNLI | +0.005 | 15/32 |
| legal: Diversity | +0.080 | 4/20 |

MiniLM shows the same order. Its topic families gain 0.086–0.088 bits, and SCDBP, toxicity and Diversity are about even or slightly worse. Across tasks, the strongest single sign of a loss is 1-nearest-neighbour accuracy far below LR accuracy (Spearman ρ = −0.36 against the relative gain, C ≥ 10 run; `proto/results/results_sslr_mteb_features.txt`).

## The learned level weights

The 16 weights are sparse: one main temperature, plus small negative weight at the cold and the broad end. They were refitted at each task's chosen setting: 400 vectors for BGE and 100 for MiniLM (`proto/mteb_cvec.py`, `proto/mteb_cvec_analysis.py`, `proto/results/results_sslr_mteb_cvec.txt`).

![Mean, median and 10–90 % band of the level weights](../proto/results/figures/cvec_profiles.png)

- **One or two levels carry the weight:** 61 % of BGE tasks put positive weight on a single level and 29 % on two neighbouring ones.
- **The peak follows the distance scale:** τ_peak ≈ 0.17 × the median nearest-neighbour distance d₁ of the stored examples.
  - The ratio is 0.169 for BGE (middle half 0.15–0.19) and 0.183 for MiniLM.
  - MiniLM's d₁ is 1.54× larger, and its peak sits one octave hotter (τ 0.16 against 0.08).
- **A centre-minus-surround shape:** the negative weight has a median total of 0.3. It falls on the coldest levels, near a 1-nearest-neighbour copy, and on the broadest level, near the global class frequencies.
- **A small dictionary describes it:** 2 non-negative atoms reconstruct 81 % of the BGE vectors and 4 atoms 89 %. Each atom is one positive spike with the small cold negative block.
- **Stable per task:** the peak moves by 0.23 levels (standard deviation) across the 4 splits, against 1.8 levels between tasks.
- **Cold picks lose:** 13 BGE tasks chose a peak below τ ≈ 0.04 and lose to LR by +0.039 bits. The other 87 win by −0.022 bits.

The per-task weights for BGE split 0 are shown below.

![Shared level weights per task, BGE split 0](../proto/results/figures/cvec_bge.png)

## Adaptive and learned temperatures (running)

Three replacements for the 16-level ladder are being tested on all 100 tasks: BGE on 4 splits and MiniLM on 1, 500 jobs in all (`proto/sslr_tau.py`). Only about 10 tasks per encoder have finished, too few to compare.

- **Adaptive τ, c = 1:** one reading at τ = 0.17 × d₁, with no τ search and no level weights.
- **Adaptive τ, 3 levels:** readings at 0.17 × d₁ / 8, 0.17 × d₁ and 0.905, with 3 shared weights.
- **Learned τ, 3 levels:** the same 3 levels, with log τ fitted jointly with c, W and b, starting from the adaptive values.

On the first 7 tasks of each encoder, all three beat LR. On BGE they are close to 16 levels: −0.009 to −0.013 bits against −0.012. On MiniLM they reach about half of the 16-level gain: −0.015 to −0.022 bits against −0.043.

## Caveats and next steps

- **Small tasks:** LegalBench tasks are both smaller and more templated, so the effects of size and of template structure cannot be fully separated. With about 150 examples, validation selection rests on about 38 points.
- **Refit noise:** the level-size penalty is not convex. The refitted weight vectors match the sweep's Σ|c| within 0.1 on 65 % (BGE) and 83 % (MiniLM) of tasks. The peak location, which the analysis relies on, is stable.
- **Missing baselines:** no gradient boosting and no fine-tuned encoder yet.
- **Next, the output softmax of a language model:** kNN-LM mixes an LM's softmax with a single-temperature neighbour reading over stored hidden states. A multi-scale, signed version on a frozen small LM (GPT-2 small or Pythia-160M) is the direct analogue of these results and needs no LM training.
- **Next, attention inside an encoder such as MiniLM:** each head would mix softmax attention at 2–3 temperatures with signed weights.
  - With c = (0, 1, 0) the head equals the pretrained one, so MiniLM can be converted and fine-tuned from where it is.
  - Differential Transformer (2024) reports gains from a related difference of two attention maps.
  - This needs about 8–10 GB of GPU memory; about 2 GB is free now.


## Encoder alignment and classification

*2026-12-21*

**Classification.** The recommended six-family portfolio, `619 + e5`, adds a joint BGE, E5 and TF-IDF model to 619. It lowered mean test loss by 0.0194 bits per row on 24 non-legal tasks and 0.0146 on 30 legal tasks. Adding MPNet as a seventh family yielded a further 0.0055 and 0.0005 bits respectively. The [MPNet report](mpnet_extension.md) details the task splits, uncertainty and the four additional small legal tasks.

**Cross-encoder retrieval.** The independent `rot-e5-bge` project fitted a single centered orthogonal Procrustes map using 42,757 paired training texts from 100 development tasks. It evaluated 22,672 distinct texts from the test partitions of the 24 non-legal tasks. Each query searched its own task’s gallery of 498–1,000 texts. A tie for first counted as a miss.

| Method | E5 → BGE top 1 | BGE → E5 top 1 | Mean paired cosine |
|---|---:|---:|---:|
| Centered rotation | 99.03% | 98.54% | 0.594 |
| Project BGE to the paired axes and renormalize | 99.19% | 98.54% | 0.623 |
| Shuffle training pairs before fitting | 0.09% | 0.07% | −0.012 |

These are equal-weight task averages. The high retrieval rates show that the encoders share enough structure to identify the same document among alternatives. The paired cosine remains far below one. Whether the map preserves relevance between different texts or improves classification remains open.

**Next classification test.** The map embeds 384 E5 coordinates in 768 BGE dimensions. For paired documents, retain the scaled sum and difference of the aligned coordinates plus the 384 remaining BGE coordinates. With a free intercept and one isotropic L2 penalty, a linear classifier on all three blocks should reproduce the optimum on the original normalized concatenation. Check that equivalence first. Then test separate block penalties or neighborhood scores with model selection confined to the training folds. Keep alignment training texts disjoint from downstream evaluation texts.
