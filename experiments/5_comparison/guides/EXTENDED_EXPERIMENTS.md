# Remaining Can parameter ablations and a fresh-seed larger grid

[Notebook 19](../notebooks/19_can_parameter_ablations.ipynb) uses the same four real Can inputs as 17. It is separate from Square notebook 18 and does not edit the running Can notebook 17. GPU and Internet are required. Queue it when a GPU slot is available; if 17 and 18 occupy the available slots, start 19 after 17 finishes rather than duplicating running jobs.

## Default: parameter ablations

`MODE='ablations'`, three fresh starts, four-hour soft evaluation limit and up to two GPU workers. Twelve variants × five conditions × three starts = **180 planned exploratory episodes**. Seeds 60000–60002 are disjoint from notebook 17's default 50000 range, nominal integration 30000 range and calibration 20000 range.

| Component | Prespecified values | Reference and interpretation |
| --- | --- | --- |
| Candidate count K | 1, 4, 8, 16 | SG K=8 reference; same score-based rule, all other recovery settings fixed |
| Failed-chunk penalty lambda | 0, 0.5, 1, 2 | Failure-aware lambda=1 reference; lambda=0 removes the penalty and should agree with ordinary ranking under equivalent samples |
| Minimum checkpoint age | 8, 16, 32, 64 task-phase steps | Shared SG K=8 is the age-16 reference; actual selected checkpoint phase delta is logged |
| Early abort | Off/on | SG K=8 versus early-abort, without changing to failure-aware ranking |

The age experiment studies **minimum eligibility age**, not an exactly prescribed phase delta or geometric path length. A stricter age can leave no checkpoint; that termination is part of the result. All actual phase deltas, motions and retry limits remain recorded. No duplicate age-16 or no-abort run is counted as a new independent observation when the same SG K=8 reference is reused.

Ten contrasts per condition form a declared 50-test parameter family. Holm correction retains missing cells conservatively, paired success differences use only matched completed records with equal initial-state identities, and missing/error counts stay visible. The default N=3 cannot support strong population claims. A component that never activates is recorded as unexercised. Nonzero penalty-use counts exclude lambda=0.

## Optional separate run: larger Can grid

Before examining its outcomes, set `MODE='main'`. Default N becomes 50, giving seven methods × five conditions × 50 = **1,750 planned Can episodes**, from seeds 52000–52049. These do not reuse the exploratory 17 starts or parameter-ablation starts. The three primary contrasts across four disturbances form the declared 12-test family. Nominal and early-abort contrasts remain secondary.

Selecting the large plan does not make the time quota large enough to finish it. Measure the completed 17 cost, choose a resource budget, and preserve all missing/error counts if execution stops. Original two-task completion still requires the corresponding Square model, calibration and benchmark; initial-pose out-of-training-distribution membership is not certified by these shifts. Neither a partial Can grid nor an N=3 ablation substitutes for the proposal's full sample count.

## Output, resume and source stability

The workflow uses a separate statically generated runner, `run_can_extended.py`, with explicit per-variant engine configurations. It reuses the already tested model/control/telemetry mechanics, source/artifact gates, paired initial-state identities, all videos and raw records, PNG/SVG figures, setup timeouts, per-episode timeout and soft session deadline. It does not monkeypatch the active engine or mutate notebook 17. Every variant's actual Config is in its episode record and locked plan.

Download `sg-recover-extended-experiments-report.zip`. During evaluation, `partial-extended-report.zip` is refreshed. A full saved output can be attached for verified continuation using the same plan/source hashes; changing N/severity/source after reading outcomes is not called the same prespecified run. All completed failures and earlier failed/interrupted attempts remain evidence. The planned grid size never replaces the actual completed denominator.
