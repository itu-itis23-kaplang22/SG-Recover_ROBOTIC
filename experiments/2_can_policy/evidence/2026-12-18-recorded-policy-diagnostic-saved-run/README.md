# Complete frozen-policy diagnostic report

Imported the owner's 3,485,151-byte `sg-recover-policy-diagnostic-report.zip`: 71 original files, run `20261218T151556455989Z`. All 24 predictions completed in 191.62 seconds excluding bootstrap, with no training or simulation. The earlier notebook export records a different run ID, `20261218T101542206861Z`, but the same windows/seeds and matching rounded metrics. These are repeated deterministic diagnostic samples, not an enlarged evaluation set.

Original/published file hashes and the archive SHA-256 are in [inventory.json](inventory.json). No host-log filtering was needed. The original archive is retained privately outside Git. Source, license, normalizers, predictions, metrics and original figures are preserved. Actual policy weights remain external saved training artifacts.

## Verification

[verification.json](verification.json) records checks of the executed diagnostic/loader/metric source hashes, every pinned upstream file, original fit-normalizer file identities, and full prediction shapes/finiteness. Physical position/rotation and sign-agreement metrics were independently recalculated from the 24 saved prediction/reference pairs and agree with the report. Saved metrics also agree with the rounded table in the previously supplied notebook.

## Findings from complete predictions

| Task / partition | Position error | Rotation error | Gripper sign agreement |
| --- | --- | --- | --- |
| Can / fit | 6.30 cm | 14.66 degrees | 93.75% |
| Can / validation | 5.01 cm | 10.20 degrees | 96.875% |
| Square / fit | 3.31 cm | 13.34 degrees | 100% |
| Square / validation | 5.25 cm | 11.24 degrees | 67.1875% |

All values describe generated executed offsets 1–8 on selected recorded windows, not task success. Two draws of one window and adjacent offsets are correlated. Only four validation and two fit trajectories contribute per task; phases also differ. A demonstrated action sequence is one valid behavior, so mismatch alone does not prove an alternate plan fails.

- Can validation `demo_66`, start 75, averages **8.87 cm** position error across two draws. Can fit `demo_72`, start 70, averages **8.55 cm**. The pooled 5.01 cm validation average hides this variation. Poor examples occur in the fit partition too; general overfitting is not established.
- Square validation has **21 wrong signs out of 64 generated executed offsets**, concentrated in two windows. In `demo_182`, start 56, seed 31001 is wrong in 6/8 offsets and seed 31002 in 8/8. In `demo_188`, start 124, seed 31002 is wrong in 7/8 while seed 31001 is correct in all eight. This adds a concrete stochastic-consistency concern to the earlier observed timing mismatch.
- Can's recorded validation closing-command signs are correct on all 30 closing-target generated offsets. The earlier live opening-dominated behavior therefore cannot be explained by a universal inability to emit a closing command. Live scene/control differences and closed-loop drift remain unresolved.
- The policies improve substantially on a fit-only constant action reference, while the previous-demo-target persistence reference has lower short-horizon physical errors in the selected validation windows. Neither baseline is a manipulation-success benchmark.

![Per-window error diagnosis](per-window-diagnosis.png)

## Retained evidence

- [artifacts/predictions.jsonl](artifacts/predictions.jsonl): all 24 full 16x10 predictions and matching reference actions.
- [artifacts/action-errors.csv](artifacts/action-errors.csv): 768 full-horizon rows across the model and two reference methods.
- [artifacts/metrics.csv](artifacts/metrics.csv): full-precision group aggregates.
- [artifacts/selected-windows.json](artifacts/selected-windows.json): original trajectory, start/phase and partition selections.
- [per-window-diagnosis.csv](per-window-diagnosis.csv): derived averages and wrong-command counts by seed/window.
- [artifacts/report.html](artifacts/report.html): original standalone illustrated report.

## Decision

Prioritize a bounded Can baseline-quality intervention, using unchanged original checkpoints as controls and measured before/after action errors plus matched live trials. The initial budget was only 1,000 updates; these errors motivate testing additional learning, but do not prove training duration is the sole cause. Keep the scene/control compatibility question open. The [extension plan](../../guides/CAN_BASELINE_EXTENSION_PLAN.md) specifies a proposed experiment; it is not an executed run or a ready replacement for strict resume settings. Do not fit recovery scores or collect success-calibration data from an unvalidated baseline.
