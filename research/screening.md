# MiniLM screens BGE (from 2026-12-13)

Starting 2026-12-13, an E idea runs on its 100 BGE tasks only if its MiniLM result
passes a screen. Before that date, every idea ran 200 times (100 BGE and 100 MiniLM tasks).

## Why

- **The BGE half was the bottleneck.**
  - BGE runs on the shared CPU: 7 runners with 4 threads each, while the machine sits at a
    load of about 55 on 32 cores, about half of it from other users.
  - MiniLM runs on the GPU: about 1,200 runs a day, against about 600 for BGE, and only 35
    in the 6 hours before the switch. Slow ideas such as 124 took 1 to 1.5 h per task.
  - With about 146 E ideas not yet started, the BGE half would have needed about 25 more days.
- **Most ideas lose.** Of the first 15 finished ideas, 7 won on BGE and 8 lost. An idea that
  is clearly worse on MiniLM has never been a winner on BGE. Measuring those losers to the
  same precision on BGE taught nothing new.
- **The MiniLM side is the cheaper and wider screen.** The two encoders agree on sign for
  the large effects, and MiniLM's effects are usually larger in magnitude (idea 93: −0.053
  on MiniLM against −0.003 on BGE). A weaker base encoder leaves more for the memory to fix.

## The rule (`proto/screen.py`)

1. **Wait for MiniLM.** The idea is *pending* until at least 95 of its 100 MiniLM tasks
   are in.
2. **Skip BGE** if the MiniLM mean Δ against the reference (idea 0, or 9999 for 132 and 133)
   exceeds 2 standard errors above zero. That is, skip only when the idea is significantly
   worse on MiniLM.
3. **Otherwise run BGE**: wins and anything within noise of neutral still get all 200 runs.

**Scope and overrides:**
- Only ideas 1–400 are screened. References (0, 9999), variants (860, 1320, 2010, …),
  dumps (90000) and the other encoders and domains (2610/2611 with `ENCS=`) are not.
- An idea listed in `proto/results/ideas/bge_always.txt` runs on BGE regardless of the
  screen. Use it for ideas that cannot run on MiniLM, or whose mechanism is BGE-specific.
- `SCREEN=0 ./ideas_worker.sh …` turns the gate off for one run.
- The verdict is cached in `results/ideas/<id>/screen.txt` once all 100 MiniLM tasks are in.

## Check against the 15 finished ideas

The rule was chosen so that it would have kept every idea that won on BGE.

| Idea | MiniLM Δ ± SE | Screen | BGE Δ ± SE | BGE outcome |
|---|---|---|---|---|
| 93 | −0.0525 ± 0.0084 | run | −0.0033 ± 0.0029 | win |
| 132 | −0.0193 ± 0.0044 | run | −0.0201 ± 0.0042 | win |
| 133 | −0.0103 ± 0.0026 | run | −0.0100 ± 0.0025 | win |
| 72 | +0.0001 ± 0.0026 | run | −0.0071 ± 0.0037 | win |
| 143 | −0.0010 ± 0.0009 | run | −0.0049 ± 0.0027 | win |
| 68 | +0.0075 ± 0.0041 | run | −0.0032 ± 0.0042 | win (noise) |
| 78 | +0.0036 ± 0.0028 | run | −0.0025 ± 0.0029 | win (noise) |
| 232 | +0.0021 ± 0.0028 | run | +0.0008 ± 0.0029 | neutral |
| 3 | +0.0022 ± 0.0023 | run | +0.0044 ± 0.0024 | loss |
| 2 | +0.0079 ± 0.0031 | skip | +0.0014 ± 0.0037 | loss |
| 71 | +0.0155 ± 0.0051 | skip | +0.0016 ± 0.0051 | loss |
| 82 | +0.0086 ± 0.0034 | skip | +0.0108 ± 0.0033 | loss |
| 80 | +0.0184 ± 0.0053 | skip | +0.0089 ± 0.0053 | loss |
| 29 | +0.0232 ± 0.0096 | skip | +0.0226 ± 0.0100 | loss |
| 81 | +0.1531 ± 0.0472 | skip | +0.1099 ± 0.0514 | loss |

- **Every BGE winner passes the screen.** Ideas 68 and 78 pass only because the rule is
  "not significantly worse" rather than "better". A stricter rule (MiniLM Δ ≤ 0) would have
  dropped both, even though their BGE results lean towards winning, so the looser rule was
  chosen.
- **Every skipped idea lost on BGE.** None of the 6 skipped ideas came close to winning there.
- **Savings:** 6 of 15 ideas skipped, which saves about 40 % of the BGE runs. The BGE half
  should no longer be the bottleneck.

## What this costs

- A screened-out idea gets only its MiniLM Δ. A loss that is specific to MiniLM and would
  have been a small BGE win (like 2 or 71, whose BGE Δ was close to zero) is no longer
  measured on BGE. The prior-against-measured ranking in `idea_notes.md` and
  `idea_trials.md` therefore compares the prior with the MiniLM Δ for these ideas, and marks
  them *MiniLM only*.
- MiniLM is now the bottleneck: about 146 ideas × 100 runs. A second GPU runner was added on
  2026-12-13 (2 threads; about 9 GB of GPU memory was free alongside llama-server).

## Changes made at the switch

- `ideas_worker.sh` calls `screen.py` before the BGE task loop.
- `ideas_queue.sh`: when a CPU pass does nothing while a cuda runner is alive, the runner
  sleeps 10 min instead of exiting, because its work may be waiting on the screen.
- `ideas_wait.sh` counts a screened-out idea as finished.
- The 7 BGE workers still running idea 124 were stopped, with 81 of its 100 BGE tasks done
  at +0.028 (MiniLM +0.035 ± 0.008, so it fails the screen). Idea 187 (MiniLM +0.020 ± 0.007)
  never started on BGE.

## Overrides

- **54 (let Σc float), 2026-12-13.** MiniLM is significantly worse (+0.0076 ± 0.0033), but the 52 BGE
  runs made before the screen lean towards a win: −0.0048 ± 0.0060, better on 38/52 (sign p = 0.001).
  This is the encoder disagreement the screen can hide, so the remaining 48 BGE tasks run as well.
  **Outcome (2026-12-14):** BGE ended at −0.0025 ± 0.0031, better on 56/93 (sign p = 0.06), not a
  win; the early lean came from the order of the tasks. The override changed no verdict.
