# Can extension completed: learning improved, live task success unchanged

Run `20261218T205342700319Z` from the owner's `sg-recover-can-extension-report.zip`. All six pipeline phases returned zero. Can completed **2,500 additional updates**, reaching global step **3,500**; the fixed validation panel selected the step-3,500 EMA checkpoint. The exact serialized continuation test passed. Total pipeline time was 5,800.08 seconds, approximately 96.7 minutes; the training phase itself took approximately 53.5 minutes.

The supplied ZIP contains **243 original evidence files**, including **64 PNG figures, 12 SVG figures and all six MP4 episode videos**. Original file bytes are preserved. The complete original ZIP is retained privately outside Git; [publication-inventory.json](publication-inventory.json) records its digest and per-file original/published digests. No log filtering was needed. The original [output-inventory.json](output-inventory.json) was checked against all 242 listed small files before import.

## Measured before/after results

| Measurement | Original, step 1,000 | Selected extension, step 3,500 |
| --- | --- | --- |
| EMA flow MSE, same fixed 16-window panel | 0.135142 | 0.098059 |
| Generated validation position error, same 10 windows/two draws | 4.7808 cm | 3.2203 cm |
| Generated validation rotation error | 11.2756 degrees | 7.9519 degrees |
| Generated validation gripper absolute command error | 0.279922 | 0.199764 |
| Generated validation gripper command-sign agreement | 90.000% | 91.875% |
| Live Can success, same three seeds | **0/3** | **0/3** |

The recorded-observation validation position error decreased by **32.6%**, rotation error by **29.5%** and gripper absolute error by **28.6%**. These are action-imitation improvements, not manipulation success or recovery benefit. The 16-window flow panel differs from the original eight-window training panel: do not compare 0.098059 with the old 0.121387 as though their validation samples were identical.

All six live episodes completed 400 control steps and 50 plans with no success. Seeds 21001, 21002 and 21003 are paired between policies; they are a small descriptive comparison and repeat historical seeds. Do not pool them with previous pilot exports as additional independent samples. No recovery, score fitting, calibration or main benchmark was executed.

![Paired recorded-observation errors](comparison-figures/paired-offline-errors.png)

![Learning curves](comparison-figures/learning-curves.png)

## Verification performed at import

[import-verification.json](import-verification.json) records the checks:

- All original small-file hashes/sizes match the supplied output inventory; no model payload is included in the ZIP.
- `training.csv`, `training.jsonl` and `sample-windows.jsonl` each retain 3,500 canonical updates. The first 1,000 CSV records exactly match the archived parent run.
- The stage-local learning rate was checked for every new update. The validation records cover global steps 1,000, 1,500, 2,000, 2,500, 3,000 and 3,500 on the same 16-window panel.
- Parent/stage identity, source/upstream hashes, normalizer/config hashes and the equal resumed/uninterrupted numerical digests match the records.
- Physical position, rotation and command-sign metrics were independently recalculated from all **24 before and 24 after full predictions** and agree with the published aggregates.
- Each of the six live episodes retains 400 step records, 50 full plan records and an MP4 video. The archived terminal episode outcomes agree with the paired comparison.

These checks verify the supplied records and their consistency. Actual new model-weight bytes are outside this ZIP and were not rehashed locally.

## Evidence navigation

- [report.html](report.html): original standalone illustrated pipeline report.
- [pipeline-status.json](pipeline-status.json), [artifacts/summary.json](artifacts/summary.json): phase and training completion.
- [offline-comparison.csv](offline-comparison.csv), [paired-action-changes.csv](paired-action-changes.csv): aggregate and raw matched action comparisons.
- [paired-live-outcomes.csv](paired-live-outcomes.csv), [live-comparison.csv](live-comparison.csv): paired seeds, statuses and outcomes.
- [artifacts/can/training.csv](artifacts/can/training.csv), [artifacts/can/validation.csv](artifacts/can/validation.csv): optimizer history and fixed-panel measurements.
- [artifacts/can/stage-transition.json](artifacts/can/stage-transition.json), [artifacts/can/resume-test.json](artifacts/can/resume-test.json): full-state lineage and serialization gate.
- `offline/before/`, `offline/after/`: individual chunks, cohort tables, reference actions, camera/action figures and illustrated reports.
- `live/before/`, `live/after/`: all six videos, initial/final images, steps, plans and controller/renderer records.
- `runtime-code/`, `upstream-source/`, `process-logs/`: executed code, original upstream license and per-phase output.

## Weights to keep in the saved Kaggle output

| Artifact | Bytes | Recorded SHA-256 |
| --- | --- | --- |
| `artifacts/can/best.pt` | 1,112,201,791 | `da151b03703763f29bff407b246b52c8750fa7a232c076b25310d86812f71595` |
| `artifacts/can/last.pt` | 4,450,384,076 | `38f17b729e811ef064fb22d29a8e881cccfffe959dfd18a49b7d64b41ef2314c` |

Both records select/global-step 3,500. Preserve these actual files, their metadata and source in the full saved notebook-08 output, approximately 5.56 GB of weight/state bytes. The small report and Git repository are not a weight backup. Original SG-04 weights remain the historical control.

## Interpretation and next research gate

The bounded training intervention improved measured recorded-observation precision, but produced no success in the matched live pilot. More updates alone have not established a usable baseline. Before another long training expansion, inspect contact/grasp behavior and command tracking, compare live versus recorded observation/action conventions and audit modern/legacy scene compatibility. A matched-state demonstration-action replay remains valuable only after checking XML, joint/state layouts and reset compatibility. Do not load old simulator state arrays blindly into a different modern scene.

Live baseline capability, successful independent calibration rollouts, learned scoring and end-to-end recovery comparisons remain outstanding. This completed engineering/training experiment is evidence to guide that work; it is not a successful SG-Recover benchmark.
