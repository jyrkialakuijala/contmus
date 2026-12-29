# Prototype: soft key–value context models, with and without contrast

Synthetic task (`data.py`): 5 classes, 4 informative + 4 pure-noise dims,
each class a mixture of Gaussian / Student-t / rotated-Laplace components
drawn largely from a *shared* bank (heavy overlap), unequal priors, 5 % label
noise. The exact Bayes posterior is known, so results are reported as
bits/label and as excess over the Bayes floor H(Y|X).

Models (`models.py`):

| name | what |
|---|---|
| prior | class frequencies only |
| hard-kmeans | classical hard context model: k-means cells + Dirichlet counts |
| mlp | 2×64 ReLU net, early stopping on 20 % validation |
| kv-soft | soft key–value context: softmax over keys in a learned diagonal metric, values = soft counts with Dirichlet backoff to the prior |
| kv-contrast | same keys, plus a blurred copy (temperature τ_b > 1); combined as `p ∝ p_sharp^(1+α) / p_blur^α`, with `α = α₀ + α₁·log(1+evidence)` |
| kv-shared | the blur is *the same model*: values counted once with the sharp weights; only the read-out temperature differs |
| kv-local | per-key lookup at the same key positions: each key i stores (τ_low,i, τ_high,i, mix_i); weights use a Gaussian normalizer (−D/2·log τ_i) so wide keys do not dominate; `log p ∝ (1+mix(x))·log p_low − mix(x)·log p_high`, `mix(x) = Σ w_low,i·mix_i + α₁·log(1+evidence)`; per-key deviations from the global values carry a Gaussian prior (σ) as their description-length cost |
| *-hard | the sharp softmax replaced by nearest key (τ → 0): the verifiable, finite-leaf form |

Only structure is learned by gradient (metric, τ_b, α, Dirichlet strength;
≈ D+4 parameters), on leave-one-out bits. Keys are placed by k-means in the
learned metric and re-placed each round. Letting the keys learn by gradient too
(`learn_keys=True`) over-fits the LOO objective badly: keys carve cells that
contain only same-class points.

Run: `python3 run.py` (≈ 4–5 min on 8 cores) or
`python3 run.py --sizes 300 3000 --seeds 1`. Last full results: `results/results.txt`.

## Other scripts

| script | what it runs | results |
|---|---|---|
| `pointwise.py` | one key–value pair per training sample; one temperature or a 16-level ladder | `results/results_pointwise.txt` |
| `ladder.py`, `run_ladder.py` | 16-level temperature ladder on clustered keys | (stopped early) |
| `analyze3000.py` | learned temperatures and which ingredient of the two-temperature model matters | `results/results_analyze3000.txt` |
| `strict.py` | only temperatures learned (metric fixed); per-sample temperatures | `results/results_strict.txt` |
| `smooth.py` | per-sample temperatures with softmax-weighted smoothness penalty, fixed or self-temperature | `results/results_smooth.txt`, `results/results_selftemp.txt` |
| `longtrain.py` | 10 000-step training with 300–400 samples | `results/results_long300.txt`, `results/results_long400.txt` |
| `tiny.py`, `nn_tiny.py` | 2–100 samples, stored-sample models and neural nets | `results/results_tiny.txt`, `results/results_nn_tiny.txt` |
| `trace_temp.py` | best single temperature per sample count, no metric | `results/results_trace_temp.txt` |
| `temp_grid.py` | metric trained at each of 16 fixed temperatures | `results/results_temp_grid_*.txt` |
| `contrast_grid.py` | fixed mixes such as +1.25 / −0.25 over two temperatures | `results/results_contrast_*.txt` |
| `varscale.py` | temperature chosen on a validation split; standard problem and one with strongly varying component widths; one temperature, fixed contrast, per-sample temperatures | `results/results_varscale_*.txt` |
| `banking77_embed.py`, `banking77.py` | Banking77 intents on frozen sentence embeddings: stored-sample model with one temperature, linear and log-space contrast, learned weights, per-sample temperatures; logistic-regression baseline | `results/results_banking77_*.txt` |
| `nlupp.py` | NLU++ multi-label intents (banking, hotels; same PolyAI collection as Banking77): each intent a yes/no outcome from the stored samples; one temperature, two-temperature contrast, 16-level ladders, with and without a trained metric; one-vs-rest logistic regression | `results/results_nlupp_*.txt` |
| `sslr.py` | scale-space logistic regression: LR logits plus the log-space readings at one, two or 16 temperatures, with level weights pulled towards Σc = 1 and Σ\|c\| = 1.25–1.5; NLU++, Banking77 and MTEB tasks; `--fixed` for fixed contrasts, `--sweep` / `--low-c` for the MTEB sweeps | `results/results_sslr_*.txt`, `results/sslr/` |
| `mteb_sweep.py`, `mteb_summary.py`, `mteb_extra_summary.py` | 100 English single-label classification tasks from MTEB: selection, pooling and splitting, BGE/MiniLM embeddings; paired and per-family summaries | `results/results_sslr_mteb.txt` |
| `ideas.py`, `ideas_s4.py`–`ideas_s8.py`, `ideas_x.py`, `ideas_x2.py`, `ideas_b.py`, `ideas_e2.py`, `ideas_a.py`, `ideas_ml.py` | unified benchmark harness for the improvement search, ablations, cross-encoder / non-text / multilingual sweeps, and diagnostic dumps (`90000`) | `results/ideas/<id>/` |
| `ideas_combo.py` | multi-bank winner combinations (`500`–`508`), including per-bank excess-surround penalty (`504`, inductive `507`) and exact full-grid multi-family BMA (`505`, `506`, inductive `508`) | `results/ideas/50*/` |
| `ideas_next.py`, `ideas_wave1b.py` | Wave 1A (`600`–`607`: Sobolev convex `c`, Dirichlet PPM, active/LDA & scale-dependent whitening, OOF $W$-subspace, inductive diffusion, full-data ALO BMA) and Wave 1B (`608`–`614`: Coifman–Lafon/Sinkhorn, $N_{\text{eff}}$ entropy ladder, pullback Fisher–Rao, Tweedie residual, $q$-log, Poincaré hyperbolic, Forman–Ricci flow) | `results/ideas/60*/`, `results/ideas/61*/` |
| `ideas_cache.py` | zero-cost selection and BMA methods computed directly from `results/ideas/0/*.npz` (`720` full-grid BMA, `721` LR-BMA control, `722` `a=0.003` half-grid BMA, `723` Jeffreys-mixture BMA) | `results/ideas/72*/` |
| `champion.py` | the recommended 7-family model in one program, one task per process, on the GPU or one core; `report` compares the constant and the leave-one-out backoff prior, `compare` the portfolios, `multilingual` the 43 tasks in 8 languages | `results/champion_prior.json`, `results/champion_dev.json`, `results/champion_multilingual.json`, `results/champion_fresh.json`, `../research/idea_notes.md` |
| `confirm_splits.py` | fresh-split (`1`–`3`) and non-legal held-out pool (`img`, `tab`, `pair`, `massive`, `ml_bgem3`) confirmation runner & pure-stdlib summarizer | `results/confirm/`, `../research/confirmation.md` |
| `ideas_queue.sh`, `ideas_worker.sh`, `aux_queue.sh`, `ml_queue.sh`, `screen.py`, `ideas_summary.py` | lock-based CPU/GPU queue runners, MiniLM screening gate (exempting Track D baselines), and track-separated / family-clustered `research/idea_trials.md` generator | `results/ideas/queue.txt`, `../research/idea_trials.md` |
| `analyses.py`, `xp_knnlm.py`, `xp_tinylm.py`, `xp_llm.py`, `xp_translate.py`, `xp_other.py`, `xp_sim.py`, `xp_finetune.py` | meta-analyses, kNN-LM, TinyLM, LLM zero/few-shot and translate-test, streaming/continual/unlearning, and fine-tuning experiments | `results/analyses/`, `results/xp/` |

## Known issues

- Except in `varscale.py`, there is no validation set: temperature grids report the best setting on the
  test set, and prior width, penalty strength and step counts were chosen
  after looking at test results.
- The neural-net baseline is small and lightly tuned. (`knn` and `gbm`
  baselines were added to `run.py` on 2026-12-21; the GBM is untuned and
  loses to the prior on the synthetic problem, so treat it as a floor, not
  a tuned competitor.)
- Fixed on 2026-12-21 (recorded results predate the fixes): the LOO backoff
  prior now excludes the query's own label in `sslr.readings`,
  `ideas.readings_d`, `ideas_s5.kernel_readings`, the Wave 1B helpers,
  `sslr_tau.TauSSLR.read` and `models.KVContext`, and in the same-pattern
  experiment helpers `ideas_s4.readings_w`, `ideas_s4` box ladder and
  example-weights, `ideas_s6` neighbour bands and signed kernel,
  `ideas_s7` per-class/asymmetric/no-hot-backoff readings, `ideas_x`
  class-name readings, `ideas_next` scale-dependent whitening and
  `ideas_wave2` scale-dependent readings (`audit_loo.py`, now also covering
  `readings_w`, is all OK again); `fit_kv` resets per-key local parameters when keys are re-placed
  (`reset_local=True` by default; pass `False` to reproduce the old runs);
  and the `run.py` training seeds no longer collide with the test seed at
  n=10 (they now start at 1_000_000).
- Banked from the 2026-12-21 core review (deferred, not forgotten): the one-off
  experiment scripts (`ideas_*.py`, `xp_*.py`, bench runners) still catch broad
  `except Exception` so a resumable batch keeps going and logs the traceback.
  Narrowing those catches is deferred until a script is next rerun, because
  changing its failure behaviour invalidates comparability with its recorded
  `results/` run; revisit then, one script at a time.
- Banked: a few prior-plus-kernel sites were left as designed, not leaked:
  the out-of-fold label-propagation columns (their masses already exclude
  the held-out fold), the confusion-matrix backoff (its backoff is a fitted
  per-query distribution, not the label prior), the `custom_backoff`
  variants (the backoff form is the idea under test), and the augmented
  banks in `ideas_x2` (group-masked; a per-copy LOO prior is not defined).
  Revisit only with a helper-specific invariance test like `audit_loo.py`.
- Banked: `sslr.readings` now uses squared Euclidean distance, which is
  identical to the old `2 − 2·cos` on the unit-norm embeddings every current
  caller passes, so no recorded result changes. Re-check this equivalence
  before feeding any non-normalised bank (e.g. sparse or unnormalised
  encoder output) through `readings`.
- Banked: several review findings were refuted as live bugs and kept only as
  hygiene — unclosed `open()` handles (CPython refcounting closed them),
  `axes or Axes(x)` (a valid `Axes` is always truthy), the private
  `opt._params` access (works on the pinned torch), and empty-component
  sampling in `data.Problem.sample`. The clearer forms stay in the code;
  do not re-report these as defects without a failing reproduction.

## GPU

Everything runs on the CPU as written. `pointwise.py` and `varscale.py` also
run on a GPU (`varscale.py --device cuda`), about 6× faster at 1 000 samples,
with identical results in a spot check. This needs a CUDA build of PyTorch,
e.g. in a virtual environment:

    uv venv --python 3.13 .venv
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python .venv/bin/python numpy scipy scikit-learn

## Banking77 data

`banking77_embed.py` expects `cache/banking77/train.csv` and `test.csv` from
<https://github.com/PolyAI-LDN/task-specific-datasets> (`banking_data/`), and
needs `sentence-transformers`. `cache/` is not checked in.

## NLU++ data

`nlupp.py` expects `cache/nlupp/{banking,hotels}/fold{0..19}.json` from
<https://github.com/PolyAI-LDN/task-specific-datasets> (`nlupp/data/`) and
embeds them on first use (cached next to the data).
