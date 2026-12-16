# Position of the idea search (stopped 2026-12-15)

The one-by-one benchmark of `research/improvements.md` was stopped on request on 2026-12-15. This file says where it stopped and how to resume. Results so far are in `research/idea_trials.md` (generated) and `research/idea_notes.md` (one note per idea); the screening rule is in `research/screening.md`.

## What was running, and what was stopped

- **Idea runners:** 2 GPU runners (`ideas_queue.sh 2 cuda`, MiniLM) were stopped mid-idea 161. The 7 CPU runners (BGE) had already exited after a pass that found no BGE work.
- **Other runners:** the aux runners (`aux_queue.sh`), the multilingual runners (`ml_queue.sh`) and the waiter (`ideas_wait.sh`) were stopped.
- **Clean-up:** the two lock directories of the killed workers were removed. Partial results are per task, so no finished task result is lost.
- **LLM jobs:** none were running. 335 (zero-shot) and 413 (translate-test) are complete.

## Position in the queue (`proto/results/ideas/queue.txt`, 220 entries)

| State | Count | Ideas |
| --- | --- | --- |
| Complete, or decided by the screen | 72 | everything with a note in `idea_notes.md`; the last are 60, 86, 96, 63, 10, 11, 157 and 31 (99/100 per encoder) |
| MiniLM complete, passed the screen, BGE not run | 2 | 128 (MiniLM +0.0014), 159 (+0.0014) |
| MiniLM partial | 1 | 161 (26/100) |
| BGE-only variants, MiniLM not run | 25 | 860, 1320, 1330, 2010–2013, 2070–2073, 2270, 2350, 2600, 2640, 3100–3103, 3110–3112, 3120, 3170, 3210 |
| Not started | 120 | in queue order below |

**Not started, in queue order:** 500 501 502 241 242 226 24 26 32 33 35 36 64 87 90 100 114 125 138 174 225 244 57 92 66 106 110 115 120 136 144 149 150 153 173 188 243 250 258 43 44 47 48 73 84 91 198 264 294 39 135 116 119 137 146 148 239 257 266 109 147 163 51 55 77 56 113 228 8 13 203 139 145 16 18 111 49 97 237 248 229 171 20 121 151 170 172 19 40 46 236 252 222 127 131 38 98 140 155 227 282 283 299 313 314 321 324 325 326 327 328 329 330 331 332 333 334 338 339 340

Ideas in `improvements.md` with no entry in the queue are either class N in `idea_priors.tsv` (not run by decision) or not yet implemented.

## Next step that was planned: combining the winners

Ideas 500–502 (`proto/ideas_combo.py`, commit 8169a66) are first in the queue and have no results yet:
- **500:** 269 (two encoders) plus 95 (character n-gram bank).
- **501:** 500 plus 270 (MaxSim token bank).
- **502:** 501 plus 234 (label-spreading column).

One test task (MiniLM Diversity1) gave 0.638 bits/label for 502, against 0.793 for the reference and 0.586 for 270 alone. That may mean the shared c dilutes the strongest bank; if the full run shows the same, the next version gives each bank its own penalty. After that, the selection winners (141, 142, 61) and the refit steps (132, 133) are to be stacked on the best of 500–502.

**Update (2026-12-15, `research/synthesis_2026-12-15.md`):**
- Dump analysis showed that `269`'s concatenated LR loses `+0.0171 ± 0.0048` against `93` (own LR) on BGE (`+0.132` on Diversity), `278` (shrunk whitening) is strongly anti-correlated (`r = −0.51` to `−0.66`) with the other banks, honest validation selection across `{0, 93, 269, 95, 270, 234, 278}` already reaches `−0.0278` (BGE) / `−0.0698` (MiniLM), and exact full-grid BMA over the existing `0/*.npz` cache (`idea 720` in `proto/ideas_cache.py`) gains `−0.0109` overall (`−0.0350` vs LR, zero losing families) at zero extra compute.
- Added **503–506** to `proto/ideas_combo.py` and queued them right after `500–502` in `proto/results/ideas/queue.txt`: `503` (own-LR all-banks), `504` (per-bank excess-surround penalty, exempting 1-column banks like `234` from `T > 0` shrinkage), `505` (exact full-grid BMA across LR + 7 equal-prior specialized bank families at `a = 0.003`, with `278` merged across `ε ∈ {1, 0.1}`), and `506` (exact full-grid BMA uniting `504` own/concat LR with LR and merged `278`).
- Added cache-only BMA controls `721` (full-grid LR-BMA fairness control: `720` still beats `721` by `−0.0228 ± 0.0026`, `151/198`, `p = 6.4e-14`), `722` (`a = 0.003` half-grid BMA: `−0.0341` vs LR, `152/198`), and `723` (Jeffreys 1D mixture BMA) to `proto/ideas_cache.py`.
- Fixed runtime blockers before resuming the queue: `2600` uninformative-name fallback (`proto/ideas_x.py`), `241`/`242` CUDA default-device crash inside `SentenceTransformer` (`proto/ideas_x.py`), `31` single-class `IndexError` on `SDSEyeProtection` (`proto/ideas_s4.py`), `294` CUDA `Generator()` mismatch (`proto/ideas_e2.py`), `ideas_summary.py` `VARIANT` directory check, and `ls results/ideas/*/*.json` `ARG_MAX` risk in `ideas_queue.sh`, `aux_queue.sh`, and `ml_queue.sh`.

**Update (2026-12-16, benchmark methodology upgrades):**
- **Fairer external baselines + BMA parity (`proto/ideas_b.py`):** Removed the hardcoded `0.999·P + 0.001/K` floor in `nl_acc` (now exact `np.clip(P, 1e-12, 1.0)` matching `sslr.py`), expanded handicapped baseline grids (`327` RBF SVM down to `C=0.03`, `332` MLP with epoch checkpoints × weight decay, `321` HistGBT on 128 PCs without internal early-stopping split loss, `325` kNN-LR mixture nesting `λ ∈ {0, 1}`, `326` GPC on 32/64 PCs), and added exact full-grid BMA controls (`3211`, `3250`, `3270`, `3320`, `3380`, `3400`). Prioritized these baselines at the front of `proto/results/ideas/queue.txt` and exempted Track D baselines from MiniLM screening in `proto/screen.py`.
- **Track-separated reporting & family-clustered statistics (`proto/ideas_summary.py`, `research/idea_trials.md`):** Stopped pooling BGE + MiniLM as 200 independent observations; now reports per-encoder `mean ± cluster-SE (macro-family mean)` and paired task-level stats ($n \le 100$) across four tracks (**A** inductive same-encoder, **B** transductive, **C** multi-encoder/text banks, **D** external baselines) plus a separate screened-out section. Also added strictly inductive multi-bank combos `507` and `508` (without transductive `234`) in `proto/ideas_combo.py`.
- **L-BFGS convergence fix (`proto/sslr.py`, `proto/audit_loo.py`):** Grouped batched SSLR fits by `C` (`history_size=50`) with a warm-started solo polish for any candidate whose gradient norm exceeds `1e-4`, eliminating heterogeneous-`C` line-search interference and batched-vs-lone optima drift.
- **Held-out & fresh-split confirmation (`proto/confirm_splits.py`):** Added a confirmation runner for unseen MTEB splits (`1 2 3`) and cached non-legal pools (`img`, `tab`, `pair`, `massive`, `ml_bgem3`) with `--summarize` writing `research/confirmation.md`. Run `python3 ideas_cache.py 721 722 723` in `.venv` to populate the remaining cache BMA controls.

## Multilingual and LLM work

Complete: 401–419, including 413 (translate-test, −0.155 against BGE-M3) and 419 (translated bank next to BGE-M3, −0.220, 8/8). The LLM translations are cached in `proto/cache/mteb_texts_trans/` and the embeddings in `proto/cache/mteb/ml_trans/`. Not done: translating more tasks and languages, which needs the llama-server on 127.0.0.1:8080.

## How to resume

From `proto/`, each line started detached (`setsid nohup … < /dev/null &`):

    ./ideas_queue.sh 4 cpu      # BGE, 7 of these on the shared 32-core machine
    ./ideas_queue.sh 2 cuda     # MiniLM, 2 of these on the GPU
    ./ml_queue.sh 2             # multilingual (all queued jobs are done; picks up new lines in ml.txt)
    ./ideas_wait.sh             # returns when the next queued idea completes

Finished tasks are skipped, so the queue continues where it stopped. The MiniLM screen gates the BGE runs of ideas 1–400 (`SCREEN=0` turns it off).
