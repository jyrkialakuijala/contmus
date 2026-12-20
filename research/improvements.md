# 400 possible improvements to scale-space logistic regression

2026-12-11. Written after the 100-task MTEB runs (`research/mteb_report.md`) and with 270 of the 500 temperature-experiment jobs done.

## What the list builds on

- **The gain is real but modest:** −3.5 % bits on BGE (78/100 tasks) and −5.5 % on MiniLM (72/100), once LR's C may go down to 0.03.
- **It works where similar texts share labels:** topic −0.053, Wikipedia chemistry −0.053, sentiment −0.025 bits.
- **It fails on templated legal tasks whose label turns on one detail:** Diversity +0.080, ContractNLI +0.005, SCDBP/SCDD +0.002. The best single warning sign is 1-NN accuracy far below LR accuracy.
- **The 16 weights are one spike plus a negative surround:**
  - The spike sits at τ ≈ 0.17 · d₁, where d₁ is the median nearest-neighbour distance.
  - Negative weight (median total 0.3) falls on the coldest levels (≈ 1-NN copy) and on the broadest level (≈ class prior).
  - Σc is held at 1 by the penalty (refits 0.84–1.06); Σ|c| has median 1.6.
  - 2 NMF atoms explain 81 % of the vectors.
  - Tasks whose peak is cold (τ < 0.04) lose +0.039 bits.
- **Partial temperature results (BGE 171 pairs, MiniLM 99 tasks):**
  - Fixed adaptive τ with 3 levels: BGE −0.014, MiniLM −0.021, against 16 levels' −0.010 and −0.034 on the same tasks.
  - Learned τ is worse than fixed τ on BGE (−0.009).
  - One reading at c = 1 with no weights loses to LR (+0.026).

★ marks the items that I would do first; they are collected in the next section.

## Start here

- 1. Relative ladder
- 2. Per-query bandwidth
- 6. Prior on learned τ
- 7. Check self-match leakage in learned τ
- 12. Why MiniLM still needs 16 levels
- 21. Dictionary parametrization
- 23. Shift-equivariant atom
- 24. Predict c from task features
- 35. Orthogonalized level basis
- 41. Is the cold negative weight anti-duplicate?
- 46. Ablate the surround
- 48. Richardson-extrapolated reading
- 54. Let Σc float
- 61. Make the model nest LR
- 63. Gate on the 1-NN/LR accuracy gap
- 81. Learned linear metric
- 94. Lexical kernel
- 103. Back off to LR instead of π
- 104. Effective neighbour count as a feature
- 108. Residual readings
- 124. Stronger parametric base
- 132. Refit on all labelled data after selection
- 141. Cross-validated selection
- 161. Convex formulation
- 177. Trusted C++ core
- 181. Read the Diversity examples
- 184. Pairwise models for NLI
- 201. Learning curves
- 224. Learned example weights
- 262. Encoder strength curve
- 281. Full MDL accounting
- 301. Finish and fold in the τ results
- 321. Gradient boosting
- 361. Multi-scale kNN-LM
- 381. Derive the 0.17 ratio

## 1. Temperature ladder and adaptive τ

1. ★ **Relative ladder.** Define levels as τ_j = 0.17 · d₁ · 2^(k/2), k = −6 … +6, so the ladder moves with each task's distance scale; 9–13 relative levels may do what 16 absolute ones do, with the spike always in the middle.
2. ★ **Per-query bandwidth.** Use the query's own nearest-neighbour distance d₁(x) instead of the task median: an adaptive-bandwidth (balloon) kernel estimator, cold in dense regions and hot in sparse ones.
3. **k-th neighbour scale.** Use d_k(x) with k = 5 or 10 as the local scale; less sensitive to a single near-duplicate than d₁.
4. **Sample-point bandwidth.** Give each stored example its own τ_i = 0.17 · d₁(x_i) and compare against the per-query version.
5. **Leave-one-out τ.** Choose τ by leave-one-out likelihood of the kernel part on all 750 stored examples instead of on the ~250 (often ~38) validation points.
6. ★ **Prior on learned τ.** Unconstrained learned τ is worse than fixed adaptive τ on BGE (−0.009 vs −0.014). Add a log-normal prior centred at 0.17 · d₁ with a half-octave width.
7. ★ **Check self-match leakage in learned τ.** If a training example's own reading includes itself, the gradient pushes τ colder to memorize; verify the exclusion in `sslr_tau.py` and refit.
8. **Continuous temperature mixture.** Integrate log p over log τ with a parametric weight density (centre μ, width σ, surround depth, surround width): 4 parameters instead of 16.
9. **Denser ladder near the peak.** Quarter-octave steps within ±1 octave of 0.17 · d₁, single octaves elsewhere.
10. **Prune unused levels.** Measure how many of the 16 levels are ever used with positive weight; drop the rest except as surround anchors.
11. **Explicit anchors.** Replace the coldest and hottest levels with their limits: hard 1-NN label and the class prior π. These are where the negative weight goes anyway.
12. ★ **Why MiniLM still needs 16 levels.** On MiniLM 3 adaptive levels give −0.021 against −0.034 for 16. Look for a second peak or a wider spike in MiniLM vectors and size the adaptive ladder from that.
13. **Per-class τ.** τ_k from each class's within-class d₁; dense classes cold, diffuse classes hot.
14. **τ against n.** Kernel theory puts the optimal bandwidth ∝ n^(−1/(d_int+4)); fit the 0.17 ratio against task size and intrinsic dimension.
15. **Log-τ interpolation.** Compute readings at 16 levels once and interpolate log p linearly in log τ for any intermediate τ; continuous τ at no extra distance cost.
16. **Intrinsic-dimension scaling.** Estimate the local intrinsic dimension (TwoNN or MLE) and let τ depend on it as well as on d₁.
17. **Universality of 0.17.** Test the constant across encoders, normalizations, dimensions and modalities; if it holds, it is a rule worth a section of the paper.
18. **Temperature per output class pair.** For binary tasks, a separate τ for the positive and negative neighbour sets (asymmetric kernels).
19. **Learned τ on validation only.** Fit log τ by a hypergradient on the validation loss instead of on the training loss.
20. **Ladder warm start for learned τ.** Initialize learned τ at the task's 16-level spike position instead of at 0.17 · d₁.

## 2. Parametrizing the level weights c

21. ★ **Dictionary parametrization.** Write c = D α with the 2–4 NMF atoms; 2–4 numbers per task instead of 16 reduces overfitting on small LegalBench tasks.
22. **Dictionary as prior.** Keep 16 free weights but penalize ‖c − D α‖² instead of the Σ|c| target.
23. ★ **Shift-equivariant atom.** The atoms are the same spike at different positions: model c as one learned shape translated along log τ (one shape + one shift + one gain per task).
24. ★ **Predict c from task features.** Regress the spike position and surround depth on d₁, n, K, LR accuracy and 1-NN gap across the 100 tasks; zero-shot c for a new task, checked by leave-one-task-out.
25. **Hierarchical prior over tasks.** Learn a population distribution of c from the 500 vectors and give each task a posterior instead of a free fit.
26. **Exact Σc = 1.** Replace the R = 100 penalty by a parametrization on the constraint plane; cleaner gradients, no soft violations like the 0.84 refit.
27. **L1 instead of a Σ|c| target.** The target T ∈ {1.25, 1.5} is non-convex; an L1 strength chosen on validation is convex and reproducible.
28. **Per-class c with shrinkage.** K vectors pulled towards the shared one; helps topic tasks with unequal class densities.
29. **Query-dependent c.** A small gate c(x) from local features (d₁(x), entropy of each reading, effective neighbour count) mixes temperatures per query.
30. **Agreement gate.** Increase reading weight when the cold, peak and broad readings agree on the argmax and decrease it when they disagree.
31. **Margin gate.** Different c where the LR margin is large and where it is small; readings may only be needed near the decision boundary.
32. **Smoothness penalty.** A second-difference penalty along the ladder; test whether it helps the negative part even if the spike should stay sharp.
33. **Split c into c⁺ and c⁻.** Non-negative centre and non-negative surround with separate penalties, matching the NMF picture.
34. **Condition number of the readings.** Adjacent half-octave readings are highly correlated; report the conditioning of the 16-column block per task.
35. ★ **Orthogonalized level basis.** Fit c in a decorrelated basis (PCA or Gram–Schmidt over levels); should make refits reproducible (today only 65 % of BGE refits match the sweep within 0.1).
36. **Greedy level selection.** Forward-select 1, 2, 3 levels on validation and compare against the full ladder.
37. **Bootstrap bands on c.** Resample the stored set and report confidence bands for each task's profile.
38. **Split-averaged c.** Average c over the 4 splits per task, fix it, refit only W and b on a new split; tests whether c is a property of the task.
39. **Prior-correction term.** The broad level's negative weight acts like dividing by π^β; add β log π explicitly and see whether the broad negative weight disappears.
40. **Two-number model.** Spike weight plus β log π only; if this matches 16 levels, the surround is mostly a prior correction.

## 3. The negative weights and the centre–surround shape

41. ★ **Is the cold negative weight anti-duplicate?** Correlate the cold negative weight with the duplicate rate; deduplicate the stored set and check whether it disappears.
42. **Leave-nearest-out reading.** Add a reading that excludes the top-1 neighbour; if it absorbs the cold negative weight, the effect is "don't trust the single copy".
43. **Explicit contrast feature.** Use log p(τ_peak) − log p(τ_cold) as one feature with its own weight.
44. **Mexican-hat kernel.** A single kernel positive at short distances and negative at mid distances, compared against the signed temperature mixture.
45. **Label noise and the cold weight.** Tasks with more label noise should discount the 1-NN copy more; estimate noise per task and test the correlation.
46. ★ **Ablate the surround.** Constrain all weights to be ≥ 0 and measure the loss per family; quantifies what the negative part is worth.
47. **Higher-order kernel interpretation.** A negative cold weight resembles a bias-reducing higher-order kernel; implement a fourth-order kernel directly and compare.
48. ★ **Richardson-extrapolated reading.** 2 log p(τ) − log p(2τ) as a single feature; a principled one-parameter version of the centre–surround.
49. **Jackknife bias correction.** Jackknife-corrected kernel estimate as another one-feature alternative.
50. **Distance-binned kernel profile.** Learn a piecewise-linear signed weight over distance bins; this contains every signed temperature mixture as a special case.
51. **Logit adjustment.** Compare the broad negative weight against the standard logit adjustment by log π on the imbalanced tasks.
52. **Calibration of Σ|c| ≈ 1.6.** Check whether the sharpened outputs are over-confident in the top decile; reliability diagrams per family.
53. **The Σc = 0.84 outlier.** Find which task and setting broke the constraint and whether it is a fitting failure.
54. ★ **Let Σc float.** Lower R to 10 or 1, or drop it, and let validation choose; tempered (Σc < 1) or sharpened (> 1) readings may suit different families.
55. **Class-contrastive readings.** Subtract a fraction of the mean reading over the other classes (lateral inhibition across classes).
56. **Class-conditional density ratio.** Use log density of class-k neighbours minus log density of all neighbours as the reading, at each level.
57. **Rank-band surround.** Compute the surround from neighbours ranked k … 3k instead of from a hotter temperature.
58. **Bits contribution map.** Per task, the test bits gained or lost by the negative part alone.
59. **Sign stability.** Count tasks where the cold weight changes sign between splits.
60. **Negative weight per class.** Allow a negative reading weight for specific classes (for example contradiction in NLI, where similar text often has the opposite label).

## 4. Nesting logistic regression: do no harm

61. ★ **Make the model nest LR.** With Σc pinned to 1 the readings can never be turned off, which is why a gate was needed. Add an overall strength λ ∈ [0, 1] with c = λ c̃ so validation can return plain LR.
62. **Continuous gate on validation.** Choose λ on a fine grid instead of the binary LR-or-16 gate.
63. ★ **Gate on the 1-NN/LR accuracy gap.** Use the strongest predictor of loss (ρ = −0.36) measured on validation to shrink λ.
64. **Shrink λ with validation uncertainty.** Smaller tasks get λ pulled towards 0 in proportion to the standard error of the validation gain.
65. **Per-query λ.** λ(x) from local density and neighbour label entropy; readings switched off in regions where neighbours disagree.
66. **Template detector.** High mean neighbour similarity plus low 1-NN accuracy marks a templated task; reduce λ automatically.
67. **Peak floor.** Forbid spikes below 0.1 · d₁ (the 13 cold-peak tasks lose +0.039) and check whether they become wins.
68. **Product of experts vs mixture.** Compare the log-linear combination against a probability mixture with a learned weight at the chosen τ, per family.
69. **Stacked generalization.** Fit the combination weights on out-of-fold predictions of LR and of the kernel readings.
70. **Worst-case report.** Report the 95th-percentile loss per task, not only the mean, for every variant.
71. **Selection by one-standard-error rule.** Prefer LR unless the readings win by more than one standard error on validation.
72. **Bayesian model averaging.** Weight LR and the readings model by validation likelihood instead of picking one.
73. **Family default.** Start each task at its family's mean λ and c; deviate only with validation evidence.
74. **Out-of-family test.** Hold out whole families, learn the gate on the rest, and test it on the held-out families.
75. **Monotone guarantee check.** On training+validation, verify that the joint fit's objective is never worse than LR's; catches optimization failures.
76. **Hard negative check.** For each loss task, list the 10 test examples that lose the most bits and inspect their neighbours.
77. **Gate on encoder.** Different λ priors for BGE and MiniLM; MiniLM gains more and may want readings on more often.
78. **Abstain mode.** When the gate is uncertain, average LR and the readings model 50/50 instead of choosing.
79. **Validation bits per family dashboard.** Track how often the gate picks LR per family as a sanity check.
80. **Asymmetric cost of harm.** Weigh losses above LR more in selection than equal gains (risk-averse selection) and see what it costs on average.

## 5. Distance, metric and kernel shape

81. ★ **Learned linear metric.** Fit a low-rank projection for the reading distances by NCA on the stored set; the detail that decides a legal label may sit in a few directions.
82. **Whitening.** Remove the top principal components ("all-but-the-top") before computing cosine; the anisotropy feature suggests large common directions.
83. **Per-task centring.** Subtract the task's mean embedding before normalizing; with templated texts the mean is the template.
84. **Multi-head readings.** Several random or learned projections, each with its own readings and τ.
85. **Angular distance.** arccos instead of 2 − 2cos; changes the shape of the kernel at short distances.
86. **Heavy-tailed kernels.** Laplacian, Student-t and Cauchy kernels against the current exponential in 2 − 2cos.
87. **Rank kernel.** Weights by neighbour rank instead of distance; robust to hubs and to scale differences between tasks.
88. **Hubness correction.** CSLS or mutual-proximity rescaling of distances; hubs dominate neighbour lists in high dimensions.
89. **Local scaling.** d(x, x_i) / (σ_x σ_i) as in self-tuning spectral clustering.
90. **Top-k truncation.** Keep only the 32–128 nearest neighbours; removes far noise and makes the method cheaper.
91. **Label-aware metric.** Compute distances in the LR's logit space or on its weight-projected features.
92. **Joint adapter.** A small linear adapter on the embeddings trained through the readings by backpropagation.
93. **Two encoders.** Concatenate BGE and MiniLM embeddings for the distances, or keep two reading banks with their own c.
94. ★ **Lexical kernel.** Add a TF-IDF or BM25 reading bank; templated legal texts differ in exact words that dense embeddings blur.
95. **Character n-gram kernel.** Robust to formatting differences in contracts.
96. **Template-residual distance.** Subtract each example's projection on its nearest-neighbour cluster centre to amplify the differing detail.
97. **Mahalanobis per class.** Class-specific covariance in the kernel (a soft quadratic discriminant).
98. **Distance quantization study.** How much precision the distances need; matters for the trusted C++ core and for LUT networks.
99. **Mixed kernel.** Product of a dense and a lexical kernel at each level.
100. **Diffusion distance.** Distances on the kNN graph (random-walk) instead of direct cosine; follows the data manifold.

## 6. Backoff, priors and smoothing

101. **Backoff per level.** Choose a separately for each temperature.
102. **Backoff ∝ τ.** More smoothing at the cold levels, where the mass comes from one or two neighbours.
103. ★ **Back off to LR instead of π.** p_kj = (Σ w y + a p_LR,k) / (Σ w + a): a hierarchical model where the kernel corrects the parametric one.
104. ★ **Effective neighbour count as a feature.** n_eff = (Σw)² / Σw² per level tells the model how much each reading is worth.
105. **Local density as a feature.** log Σ_i w_i per level; low density means less reliable readings.
106. **Absolute discounting.** Subtract a fixed discount from each class mass before normalizing, as in Kneser–Ney.
107. **Soft stored labels.** Store out-of-fold LR probabilities instead of one-hot labels for the readings.
108. ★ **Residual readings.** Store y − p_LR (out-of-fold) and read the residuals; a boosting-like correction that cannot fight the linear part.
109. **Class-balanced readings.** Divide class mass by class frequency (density ratio) on imbalanced tasks.
110. **Witten–Bell escape.** Backoff from the number of distinct classes among the neighbours.
111. **PPM-style exclusion.** Blend levels by escape probabilities instead of a log-linear sum.
112. **Backoff chain.** Cold → peak → broad recursively, each backing off to the next.
113. **Stretch-domain mixing.** For binary tasks, mix stretch(p) = log(p/(1−p)) across levels as in context-mixing compressors and compare against log p.
114. **Secondary estimation (APM/SSE).** A small table indexed by quantized output probability and level agreement recalibrates the final prediction.
115. **Per-class backoff.** a_k chosen or learned per class.
116. **Smoothed prior.** Estimate π with an additive prior on tiny tasks (2 classes, ~150 examples).
117. **Test-time prior adaptation.** EM estimation of the test prior (Saerens et al.) for label shift between splits.
118. **Prior shift diagnosis.** Measure train/test prior differences on the losing legal tasks.
119. **No backoff at hot levels.** Hot levels already have mass; test removing the backoff there.
120. **Backoff learned jointly.** Make log a a trainable parameter in the fit.

## 7. The linear part and the combination

121. **Stage-wise vs joint.** Fit LR first and the readings on its residual logits, against the current joint fit.
122. **Finer C grid near the optimum.** The chosen C values cluster; refine the grid locally.
123. **Joint hyperparameter search.** Bayesian optimization over C, C_c, a and T together instead of a grid.
124. ★ **Stronger parametric base.** Replace LR with a small MLP or kernel SVM and add readings; does the gain survive a stronger base?
125. **Random Fourier features.** LR on RFF of the embeddings as both a baseline and a base model.
126. **Margin interactions.** Readings multiplied by the LR margin as extra features.
127. **Boosted trees on readings.** Feed the K × 16 readings and a PCA of the embeddings to gradient boosting.
128. **Full class × level matrix.** Unshared weights with strong regularization; measures what the sharing constraint costs or saves.
129. **Low-rank class × level weights.** Rank 1 is the shared c; test rank 2.
130. **Class-specific gain.** c_k = s_k c with a scalar per class.
131. **Bias-only readings model.** Readings without W; shows where the linear part is needed at all.
132. ★ **Refit on all labelled data after selection.** Selection uses the validation quarter; refit on train + validation and add validation examples to the memory for testing.
133. **Validation examples in memory.** Even without refit, store the 250 validation examples at test time.
134. **Multi-task LR.** Share a projection across the LegalBench tasks and keep per-task heads.
135. **Early stopping for the linear part.** Compare against pure L2.
136. **Warm start from LR.** Initialize W, b from the LR fit in every joint fit; check it never ends worse.
137. **Per-level linear bias.** A class bias per level to absorb level-specific prior effects.
138. **Readings of the linear model's errors.** Neighbours' LR log-loss as a feature of local difficulty.
139. **Cascade.** Use readings only when LR is uncertain (entropy above a threshold).
140. **Distillation back to LR.** Train an LR on the readings model's soft predictions to see how much of the gain is linear-expressible.

## 8. Selection and regularization on small tasks

141. ★ **Cross-validated selection.** 5-fold CV on the 1000 labelled examples instead of one quarter; the small LegalBench tasks select on about 38 points.
142. **Monte Carlo CV.** Repeated random validation splits to reduce selection noise.
143. **Hyperparameter ensemble.** Average the top-5 settings' predictions instead of picking one.
144. **Shrink settings to family defaults.** Pull C and τ choices towards the family medians.
145. **Bayesian evidence.** Laplace-approximated marginal likelihood for selection.
146. **MDL charge for choices.** Count the bits needed to name the selected grid point.
147. **Penalty scaled with n.** Stronger c regularization on small tasks.
148. **Level dropout.** Randomly drop levels during fitting.
149. **Embedding noise.** Gaussian noise on embeddings during fitting.
150. **Mixup.** Mixup in embedding space for the linear part.
151. **Two-stage data use.** Fit W on the train part and c on validation only.
152. **Selection regret.** Report oracle-best grid point against chosen per task.
153. **Grid pruning.** Remove grid points that are never chosen.
154. **Validation leave-one-out for kernels.** The kernel part's leave-one-out loss is exact and cheap; use it for τ and a.
155. **Bits-and-accuracy check.** Flag selections that win on bits but lose accuracy.
156. **Sample-size curve of selection noise.** Simulate how often the selected setting is the true best as n shrinks.
157. **Default-first rule.** Start from the global default (spike at 0.17 · d₁, T = 1.5) and deviate only if validation gain exceeds noise.
158. **Nested CV for the reported numbers.** Confirms that selection is not leaking into test.
159. **Grid density vs overfit.** CS_FINE has many points; test whether a coarser grid generalizes better on small tasks.
160. **Weight decay on log τ and log a.** Regularize the continuous hyperparameters when they are learned.

## 9. Optimization and reproducibility

161. ★ **Convex formulation.** With τ fixed, an L2/L1 penalty on c and the exact Σc constraint, the problem is convex; refits become reproducible.
162. **Multiple restarts.** Report how often restarts find a different c.
163. **Newton/IRLS for small tasks.** Exact second-order fits for tasks under 1000 examples.
164. **Float64 readings.** Compute log p in double precision near zero mass.
165. **Cache readings.** Store per-task, per-level readings on disk; most of the grid reuses them.
166. **Batch tasks on GPU.** Fit several tasks' grids in one batched L-BFGS when memory allows.
167. **Convergence logging.** Record gradient norms and iterations per fit; flag non-converged fits.
168. **Gradient check.** Finite-difference check of the learned-τ gradient.
169. **Separate step size for log τ.** Learned τ may need its own optimizer or preconditioning.
170. **Alternating fit.** Fix c and fit τ, then fix τ and fit c.
171. **Early stopping for learned τ.** Stop on validation loss.
172. **Hypergradient for τ and a.** Differentiate validation loss through the inner fit.
173. **Robust loss check.** Compare the log loss fit against a noise-robust loss for selection only (the reported metric stays bits).
174. **L-BFGS history and limits.** Sweep memory size and max iterations; mismatched refits may be unconverged.
175. **Deterministic seeds everywhere.** Record seeds, versions and hardware with each result JSON.
176. **Profile the pipeline.** Measure time in distances, readings and fitting.
177. ★ **Trusted C++ core.** Port the fit and the readings to C++ per DESIGN.md, with the project RNG in src/rng.h (xoshiro256** seeded through splitmix64).
178. **Unit tests for readings.** Known-answer tests: τ → 0 gives the 1-NN label, τ → ∞ gives π.
179. **Golden-file regression.** A small fixed task whose bits must not change between code versions.
180. **Result schema versioning.** Versioned JSON so summaries never mix incompatible runs.

## 10. Failure families: templated legal tasks

181. ★ **Read the Diversity examples.** Diversity loses +0.080; inspect texts and neighbours to see what the label depends on.
182. **Template subtraction.** Remove the projection on the family's mean vector or top PCs before readings.
183. **Embed only the differing span.** Diff each text against its nearest neighbour and embed the remaining words.
184. ★ **Pairwise models for NLI.** ContractNLI is premise + hypothesis; use a cross-encoder or NLI model's features instead of one pooled embedding.
185. **Separate hypothesis and premise embeddings.** Read similarity on the hypothesis part only, where the label lives.
186. **Opposite-label close pairs.** Detect high-similarity neighbours with opposite labels and down-weight the cold level locally.
187. **Local label entropy gate.** Turn readings down where the cold-level neighbour labels are mixed.
188. **Prior strength from n.** On the tiny binary SCDBP/SCDD tasks, set the backoff from task size.
189. **Paraphrase augmentation.** Augment tiny tasks with paraphrases; check it does not create label leaks.
190. **LLM-proposed features.** Let an LLM propose keyword or regex features, verified on data and kept only if they save bits (the untrusted-proposer rule in DESIGN.md).
191. **Rule system.** Express detected keyword rules as RulesToCode precedent tables and combine with the readings.
192. **Domain encoder.** Try legal-domain embedding models for the LegalBench families.
193. **Length and truncation.** Check whether failures correlate with text length beyond the 512-token limit.
194. **Long-context encoders.** Re-embed long CUAD clauses with a long-context model.
195. **Label conflicts.** Find duplicate texts with different labels in the losing tasks.
196. **Prior shift in Diversity.** Compare label balance across the four splits.
197. **Which families need the negative cold weight.** Report surround depth per family.
198. **Entity features.** Extract entities (parties, states, dates) and read on entity overlap for Diversity-type tasks.
199. **Question-aware embedding.** Embed with the task's question as an instruction prefix so the embedding focuses on the relevant detail.
200. **Accept the loss.** Document families where readings should be off and let the gate do it.

## 11. Winning families and new task types

201. ★ **Learning curves.** Vary n from 50 to the full training sets on topic tasks; gains likely grow with n, and that is the main selling point.
202. **Use full training sets.** Lift the 750-example cap for the large topic tasks.
203. **Per-class τ for large K.** Yahoo and Arxiv have many classes with unequal spread.
204. **Hierarchical labels.** Readings at each level of a label hierarchy (Wikipedia chemistry fields, Arxiv categories).
205. **Sentiment clusters.** Check whether sentiment gains come from product or domain clusters rather than polarity.
206. **Multilingual tasks.** MTEB multilingual classification with a multilingual encoder.
207. **Few-shot.** 8–64 examples per class, where readings should dominate LR.
208. **Multi-label tasks.** Per-label sigmoid outputs with readings.
209. **STS regression.** Kernel readings of continuous targets with Gaussian output bits.
210. **Pair classification.** Readings on pair embeddings.
211. **Retrieval as classification.** Reframe retrieval tasks and test the readings as rerankers.
212. **Image classification.** CLIP or DINO embeddings on small image datasets; same method.
213. **Audio classification.** CLAP embeddings on short clips (5–10 s, per the project's media rules).
214. **Tabular data.** Learned or raw-feature embeddings on standard tabular benchmarks.
215. **Out-of-distribution detection.** Use reading density as an OOD score.
216. **Selective prediction.** Risk–coverage curves with the readings' agreement as confidence.
217. **Continual learning.** Add stored examples without refitting and measure the gain.
218. **Unlearning.** Remove stored examples and measure that their influence is gone.
219. **Neighbour explanations.** Show the stored examples that carry the peak-level reading for each prediction.
220. **Time series of labels.** Streaming tasks with time-ordered memory.

## 12. The stored memory

221. **Prototype compression.** k-means per class into m centroids with counts; readings over centroids.
222. **Condensed nearest neighbour.** Keep only examples that change predictions.
223. **Edited nearest neighbour.** Remove examples whose neighbours disagree with them (noise cleaning).
224. ★ **Learned example weights.** A non-negative weight per stored example with L1 (an RBF network); prunes duplicates and noise.
225. **Per-example label smoothing.** Learn how much each stored label is trusted.
226. **Deduplication.** Remove near-duplicates before storage and test the cold-weight hypothesis (item 41).
227. **Memory vs bits.** Plot bits against memory size for the MDL accounting.
228. **Quantized memory.** int8 and binary embeddings for storage and distances.
229. **Product quantization.** PQ codes for large memories.
230. **PCA for readings only.** Compute distances in 64–128 dimensions while LR keeps the full embedding.
231. **Multi-granularity memory.** Examples, cluster centres and class means as separate banks; a data-space ladder next to the temperature ladder.
232. **Transductive memory.** Add unlabelled test points with soft labels (label propagation).
233. **Self-training.** Pseudo-label an unlabelled pool and add confident examples.
234. **Graph label propagation.** Propagate labels over the kNN graph and combine with LR.
235. **Self-exclusion audit.** Verify that every training reading excludes the example itself, in every script.
236. **Class-balanced memory.** Subsample majority classes in memory only.
237. **Coresets.** Select a subset preserving the kernel density at the peak τ.
238. **Active learning.** Pick examples to label by expected reading gain.
239. **Memory from other tasks.** Share stored examples across related LegalBench tasks with task-tagged labels.
240. **Ageing.** Down-weight old examples in streaming settings.

## 13. Label structure and outputs

241. **Label-name prior.** Use the similarity between the text and the label names' embeddings as a prior π(x).
242. **Label embeddings as a bank.** Treat label descriptions as stored examples with their own weight.
243. **Ordinal labels.** Smooth stored labels over neighbouring ordinal values for star-rating tasks.
244. **Confusion-aware smoothing.** Back off towards classes the model often confuses.
245. **Open-set rejection.** An extra "none" class driven by low density.
246. **Label noise estimates.** Estimate per-task noise from reading disagreement and report it.
247. **Class merging.** Detect classes the readings cannot separate and test whether merging them changes bits.
248. **Hierarchical softmax output.** Factor the output by a label tree for large K.
249. **Per-class reliability.** Report bits per class to find classes where readings hurt.
250. **Multi-task heads.** Related tasks sharing readings but with their own heads.
251. **Cost-sensitive decisions.** Use the calibrated outputs for decision costs and report regret.
252. **Pairwise coupling.** For large K, combine pairwise readings.
253. **Rare classes.** Separate analysis of classes with under 10 examples.
254. **Prior per split.** Report each split's prior to interpret the broad-level weight.
255. **Soft labels from annotators.** Where available, store distributions instead of one-hot labels.
256. **Calibrated abstention.** Output the readings' uncertainty as an interval.
257. **Binary specialisation.** A one-logit formulation for binary tasks instead of 2-class softmax.
258. **Class similarity matrix.** Learn which classes share neighbourhoods and use it as structure.
259. **Label-hierarchy-aware bits.** Report bits at coarse and fine label levels separately.
260. **Zero-shot start.** Begin with label-name readings only and add stored examples as they arrive.

## 14. Encoders and representations

261. **More encoders.** E5, GTE and newer small models to test whether the gain shrinks as encoders improve.
262. ★ **Encoder strength curve.** Plot gain against LR accuracy across encoders; MiniLM gains more than BGE, so the readings may compensate for weak encoders.
263. **Layer choice.** Use intermediate-layer embeddings for readings and the last layer for LR.
264. **Pooling variants.** Mean, CLS and max pooling for the readings.
265. **Fine-tuned encoder baseline.** Contrastive fine-tuning on the task, then readings.
266. **Embedding normalization study.** With and without unit normalization.
267. **Matryoshka truncation.** Readings at reduced dimensions from Matryoshka-trained encoders.
268. **Instruction prompts.** Task-specific instructions for instruction-tuned encoders.
269. **Ensembles of encoders.** Separate reading banks per encoder with shared c.
270. **Token-level late interaction.** ColBERT-style max-sim readings for detail-sensitive tasks.
271. **Chunked documents.** Max or soft-max similarity over chunks.
272. **Augmentation-invariant embeddings.** Average embeddings over paraphrases.
273. **Dimension importance.** Which embedding dimensions drive the peak-level neighbours.
274. **Encoder quantization.** fp16/int8 encoders and their effect on readings.
275. **Domain-adaptive pretraining.** A small continued pretraining on legal text.
276. **Sparse encoders.** SPLADE-type sparse embeddings as a second bank.
277. **Encoder-specific constants.** Report the 0.17 ratio for each encoder.
278. **Anisotropy correction per encoder.** Whitening tuned per encoder.
279. **Cross-lingual readings.** Store examples in one language and query in another.
280. **Throughput budget.** Bits gained per millisecond of encoder time.

## 15. Bits accounting, MDL and calibration

281. ★ **Full MDL accounting.** Add the bits for the parameters (W, b, c) and the stored labels to the code length, as DESIGN.md requires.
282. **Prequential code length.** Online coding of the test labels in order, updating the memory as labels arrive.
283. **Parameter precision.** Quantize c to a few bits and measure the loss; c has very few effective degrees of freedom.
284. **Bits for the stored memory.** Charge memory examples at their encoding cost.
285. **Reliability diagrams.** Per family, for LR and the readings model.
286. **Expected calibration error.** Report it next to bits.
287. **Sharpness vs calibration.** Decompose the log loss into calibration and refinement.
288. **Per-example bits histograms.** Where the gains come from: many small or a few large.
289. **Bits on errors only.** Separate the bits spent on correct and wrong predictions.
290. **Confidence bounds on Δ bits.** Bootstrap over test examples per task.
291. **Compression framing.** Express the result as compressing labels given texts, with a baseline compressor for comparison.
292. **Bits per parameter.** Gain per added parameter, against adding parameters to LR.
293. **Temperature scaling done right.** Fit it by CV on the full labelled set to make the calibration control stronger.
294. **Platt and isotonic controls.** Further calibration baselines.
295. **Bits under label shift.** Evaluate under resampled test priors.
296. **Accuracy vs bits disagreement.** Tasks where accuracy improves but bits worsen and the reverse.
297. **Code-length of the hyperparameters.** Include the selection cost in the MDL total.
298. **Online memory growth.** Bits as a function of how many labels have been seen.
299. **Universal coding comparison.** Compare against a CTW/PPM-style label predictor over hashed features.
300. **Report in nats and bits consistently.** Unit audit across all result files.

## 16. Experimental design and analysis

301. ★ **Finish and fold in the τ results.** Complete the 500 jobs and add them to the report.
302. **MiniLM resplits.** Run 3 more MiniLM splits to match BGE.
303. **More resplits for small tasks.** 10 splits on LegalBench tasks to reduce noise.
304. **Paired tests per family.** Wilcoxon signed-rank per family with multiple-testing correction.
305. **Mixed-effects model.** Task and split as random effects for the overall Δ.
306. **Effect size against noise.** Compare Δ to its standard error per task.
307. **Feature analysis on low-C results.** Re-run `mteb_features.py` on the low-C runs; the ρ = −0.36 figure is from the C ≥ 10 run.
308. **Predict gains before running.** Pre-register a predictor of gain from task features and test it on new tasks.
309. **New task pool.** Add MTEB tasks not yet used to test the predictions out of sample.
310. **Ablation table.** One table removing each component: surround, linear part, backoff, low C, adaptive τ.
311. **Interaction ablation.** Which pairs of components matter together.
312. **Sensitivity curves.** Bits against τ ratio, a and T per family.
313. **Random-label control.** Shuffle stored labels; the readings should give nothing.
314. **Random-embedding control.** Random projections of the embeddings; how much of the gain needs semantics.
315. **Test-set size audit.** Tasks with small test sets carry less weight; report weighted and unweighted means.
316. **Duplicate leakage audit.** Near-duplicates between stored and test sets inflate cold-level gains.
317. **Seed variance.** Repeat fits with different validation splits for the same task split.
318. **Per-family figures.** One figure per family of Δ against task size.
319. **Result provenance.** Each number in the report linked to its JSON and command line.
320. **Automated report generation.** Regenerate `mteb_report.md` tables from the result files.

## 17. Baselines and controls

321. ★ **Gradient boosting.** LightGBM on embeddings (and on PCA of them).
322. **Fine-tuned encoder.** Full fine-tuning of MiniLM per task, the strongest practical baseline.
323. **SetFit.** Contrastive few-shot fine-tuning, standard for small text classification.
324. **kNN with tuned k.** Plain kNN classifier with Laplace smoothing.
325. **kNN-LR mixture with tuned τ.** The current mixture control at the adaptive τ.
326. **Gaussian process classifier.** A principled kernel baseline with learned length scale.
327. **Kernel SVM with Platt scaling.** RBF kernel at the 0.17 · d₁ scale.
328. **Nadaraya–Watson alone.** The kernel estimator without LR.
329. **Prototype networks.** Class-mean readings with learned temperature.
330. **Label propagation.** Graph-based semi-supervised baseline.
331. **Random forest.** On embeddings.
332. **MLP with dropout.** One hidden layer.
333. **LR with polynomial features of top PCs.**
334. **Mixture of two LRs.** A non-local nonlinearity with the same parameter count.
335. **Zero-shot LLM.** Prompted classification bits from a small LLM, where tokens allow.
336. **LLM few-shot with retrieved neighbours.** In-context kNN.
337. **TabPFN on reduced embeddings.** A strong small-data baseline.
338. **Bayesian LR.** Laplace-approximated predictive distribution; tests whether the gain is just better uncertainty.
339. **Deep kernel learning.** Learned feature extractor with GP head.
340. **Ensembles of LR.** Bagged LR to separate variance reduction from locality.

## 18. Speed and scaling

341. **Approximate nearest neighbours.** HNSW/FAISS top-k readings for large memories.
342. **GPU distances in chunks.** Fit large tasks within the ~2 GB GPU memory left by llama-server.
343. **Precompute top-k lists once.** All levels read from the same neighbour list.
344. **Batched grid fits.** Already batched; extend to batch across tasks.
345. **Sparse readings.** Exploit that cold levels are effectively sparse.
346. **Fewer levels at run time.** With the adaptive 3-level model, compute only 3 readings.
347. **Streaming updates.** Incremental readings when examples are added.
348. **CPU job scheduling.** A queue that adapts thread count to the machine load (load reached ~137).
349. **Memory-mapped embeddings.** Avoid loading all tasks into RAM.
350. **Benchmark harness.** Time and memory per task per model in the result JSON.
351. **Inference latency.** Per-query cost against LR.
352. **Model export.** A compact file with W, b, c, τ and the (compressed) memory.
353. **Mixed precision distances.** fp16 distances with fp32 accumulation.
354. **Large-n test.** 100k stored examples on one big topic task.
355. **Locality-sensitive hashing.** Hashing for the cold levels only.
356. **Cluster pruning.** Skip far clusters at cold and peak levels.
357. **Reuse across splits.** Cache distances for the pooled data once per task.
358. **WebGPU/JS demo.** In-browser readings for a demo page.
359. **Embedded/edge test.** Run the C++ core on a small device.
360. **Energy per prediction.** Measure it against fine-tuned encoders.

## 19. Language models

361. ★ **Multi-scale kNN-LM.** On a frozen GPT-2 small or Pythia-160M, add signed multi-temperature readings over stored hidden states to the output softmax; the direct analogue of these results.
362. **Adaptive τ in kNN-LM.** Use the 0.17 · d₁ rule for the datastore temperature.
363. **Centre–surround in kNN-LM.** Test whether the cold negative weight reduces copy errors.
364. **Nesting gate for kNN-LM.** λ(x) from context, so the LM is recovered where the datastore is useless.
365. **Multi-temperature attention.** Each head mixes softmax attention at 2–3 temperatures with signed weights; c = (0, 1, 0) recovers the pretrained head.
366. **Differential Transformer comparison.** Compare against a difference of two attention maps.
367. **Fine-tune converted MiniLM.** Convert attention, fine-tune on MTEB tasks, compare embeddings.
368. **Attention temperature analysis.** Measure the effective d₁ in attention logits and check whether 0.17 recurs.
369. **Long-context retrieval heads.** Multi-scale readings for retrieval heads over long contexts.
370. **Output-layer readings for classification LMs.** Readings over hidden states in a fine-tuned classifier.
371. **Datastore compression.** Prototype datastores for kNN-LM using section 12 methods.
372. **Token-frequency surround.** In LMs the broad level is the unigram distribution; compare against frequency-based logit adjustment.
373. **Bits on held-out text.** Perplexity in bits per byte on a domain-shifted corpus.
374. **Domain adaptation via memory.** Add a domain datastore without training.
375. **Speculative decoding interaction.** Whether readings help draft models.
376. **Small-LM training from scratch.** A tiny LM with multi-scale attention trained from scratch at matched compute.
377. **Attention sink and surround.** Whether a negative broad-level weight reduces attention sinks.
378. **Mixture-of-temperatures in MoE routing.** Router softmax at several temperatures.
379. **GPU memory plan.** Schedule LM experiments when llama-server releases memory, or run on CPU with small models.
380. **Safety check of memories.** Datastores can leak training text; measure verbatim copying.

## 20. Theory, interpretation, writing and tooling

381. ★ **Derive the 0.17 ratio.** A theoretical estimate of the optimal bandwidth relative to d₁ for kernel class probability estimation on a sphere.
382. **Centre–surround theory.** Show when a signed temperature mixture equals a higher-order (bias-reducing) kernel.
383. **Connection to Richardson extrapolation.** Formalize the cold-negative weight.
384. **Scale-space framing.** Relate the ladder to scale-space theory and the retina's difference-of-Gaussians receptive fields.
385. **Generalization bound.** A bound for LR plus a fixed number of kernel readings.
386. **Bias–variance decomposition.** Per family, for LR and the readings.
387. **When locality helps.** A formal condition (label smoothness at scale τ relative to linear separability).
388. **Update ContrastiveSoftmax.md §5g.** Add the low-C, controls and c-vector results.
389. **Update paper.md §5.3.** Same results, in paper form.
390. **Figure set for the paper.** Family Δ chart, c profiles, τ vs d₁ scatter, learning curves.
391. **Public release of the c vectors.** JSON with task metadata for others to analyse.
392. **Reproduction script.** One command per table.
393. **Interactive explorer.** A page to browse per-task c, neighbours and bits.
394. **Code cleanup.** Merge `sslr.py` and `sslr_tau.py` model definitions.
395. **Library API.** A scikit-learn-compatible estimator.
396. **Documentation of failure modes.** A short guide on when not to use the method.
397. **Comparison with context mixing.** Relate level weights to PAQ mixer weights and their negative values.
398. **Related work survey.** kNN-LM, adaptive kernel estimators, deep kernel learning, Differential Transformer, logit adjustment.
399. **Rules-to-code bridge.** Show how a spike-level reading becomes a precedent table entry (RulesToCode.md).
400. **LUT network bridge.** Express readings as soft lookup tables (LUTNetworks.md) and test stacking two layers.

## 21. Multilingual (added 2026-12-12)

A much stronger multilingual check than §15's MASSIVE runs with multilingual MiniLM. Benchmark
(`proto/prep_multiling.py`): MASSIVE intent and scenario and SIB200 topics in 8 languages
(en, de, fi, zh, ja, sw, ar, ru), parallel so that translations always fall in the same half;
native German, Finnish and Chinese tasks; Amazon reviews, MTOP and multilingual sentiment in the
languages they share with the 8. Encoders: BGE-M3, multilingual E5 large and base, LaBSE,
multilingual MPNet and MiniLM, and English BGE base as a mismatched control. Ideas in
`proto/ideas_ml.py`; reference and LR are 2610 / 2611 on each encoder's cache.

401. **The method on a strong multilingual encoder.** Reference against LR on BGE-M3 over every task and language.
402. **Encoder ladder, multilingual.** The same on all 7 encoders: does the gain shrink as the encoder gets stronger, as MiniLM against BGE suggested in English?
403. **Gain against language resources.** Per-language Δ on the parallel tasks, where the content is identical and only the language changes: high-resource (en, de, ru, zh, ja, ar) against lower-resource (fi, sw).
404. **Is 0.17·d₁ universal?** The τ-peak / d₁ ratio of the fitted c per language and encoder.
405. **Pooled multilingual memory.** A query reads over the stored sets of all 8 languages (8× the neighbours, all translations of the stored set); LR stays in-language.
406. **Own- and other-language banks.** Two reading banks with separate level weights, so the fit can discount cross-language neighbours.
407. **Zero-shot cross-lingual transfer.** English memory and LR, queries in another language: do readings transfer better or worse than LR weights?
408. **Language-mean centring.** Remove each language's mean embedding (from unlabelled in-language text) before reading, in the pooled (405) and zero-shot (407) settings.
409. **BGE-M3 sparse lexical bank.** A second bank on BGE-M3's learned term weights.
410. **BGE-M3 multi-vector bank.** A second bank on ColBERT MaxSim over BGE-M3's token vectors.
411. **Character n-grams across scripts.** The TF-IDF word (94) and character n-gram (95) banks on Finnish (rich morphology), Chinese and Japanese (no spaces) and the rest.
412. **Few-shot per language.** 8 and 32 examples per class (2070–2073) on the multilingual tasks.
413. **Translate-test.** Translate stored and query texts to English with the local LLM and use English BGE, against the native multilingual encoder.
414. **Native against translated data.** Do the gains on translated MASSIVE / SIB200 hold on tasks written in the language (10kGNAD, FinToxicity, TNews, Waimai, …)?
415. **Tokenizer fragmentation.** Subword tokens per character per language against Δ.
416. **Mismatched encoder.** English BGE on the non-English tasks: do the readings rescue an encoder that does not know the language more than LR does?
417. **Language-gated pooled memory.** 405 with other-language kernel weights × e^−γ, γ chosen on validation (∞ = in-language only).
418. **Two multilingual encoders.** A second bank from another multilingual encoder (93, the best English idea, in the multilingual setting).

## 22. New information and better priors (added 2026-12-20)
701. **Soft OR over sentences.** Pool sentence scores with τ log mean exp(score/τ): τ = ∞ the mean, τ → 0 the strongest sentence.
702. **Pairs of facts.** A low-rank second-order term over pairs of sentences.
703. **The learned question.** Sentence weights from similarity to a vector learned from the labels, the task description as its prior.
704. **Knockouts.** Re-encode with one sentence deleted; the change is its contribution in context.
705. **Leaky reader.** Leaky integrators over the sentences, several decay rates, forwards and backwards.
706. **Order as area.** The Lévy area (second-order path signature) of the sequence of sentence embeddings.
707. **De Bruijn text.** Names, places and amounts replaced by the index of their first mention.
708. **Order commutator.** Embedding of the text minus that of a word-shuffled copy.
709. **Negation parity.** Even and odd part of the embedding under flipping the negations.
710. **The text's own bootstrap.** Spread of the predictions over resampled sentences sets a temperature per text.
711. **Heat flow on the vocabulary.** Word counts diffused over a word-similarity graph for a time t.
712. **Surprise words.** Words weighted by −log p(word | context) of a masked language model.
713. **Classify by code length.** One small character model per class; bits to encode the text.
714. **Background English.** Word log-odds with a Dirichlet prior from the texts of other tasks.
715. **Fill in the blank.** The masked language model's word distribution for "This is about [MASK]." as features.
716. **A prior learned from other tasks.** Covariance of LR weights over other task families in place of the isotropic ridge prior.
717. **The question as prior mean.** LR weights shrunk towards the direction of the task description, not towards 0.
718. **Matched case–control.** Conditional likelihood on differences of similar texts with different labels.
719. **Encoder innovation.** Distances in the residual of e5 after its prediction from BGE.
720b. **Extrapolate to infinite data.** Logits extrapolated in 1/n from the fits on 4/5 and on all rows (720 was already used).
