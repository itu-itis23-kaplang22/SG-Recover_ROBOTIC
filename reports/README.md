## Square scores and calibration

[December 28 Square score and calibration report](2026-12-28-square-scores-calibration/README.md): scores fitted, 200 successes in 256 attempts, band refit verified. One unusual success widens the late threshold. No Square recovery comparison.

## Square baseline confirmation

[December 27 Square baseline report](2026-12-27-square-baseline-confirmation/README.md): 10/10 versus parent 0/10 on ten fresh paired starts, selected step 13888. All 388 inventory entries and 31 runtime-source hashes verified. This intermediate archive has no completed scores/band or videos; the video packaging omission is documented and repairable from full saved outputs. No Square recovery gain is claimed.

## Latest imported experiment

[Real nominal recovery integration, December 27](2026-12-27-real-recovery-nominal-pilot/README.md): 14/14 completed successes across seven methods and two starts; 1,337 physical steps; no alarms, rewinds or recovery selections. Verified all inventory/runtime-source hashes. This passes nominal integration, not a recovery-benefit comparison. Next is notebook 17's disturbed exploratory grid.

# Evidence for the final submission

Use the [final report draft](../docs/FINAL_REPORT_DRAFT.md) for cross-report synthesis and the [finishing plan](../docs/FINISHING_PLAN.md) for missing experimental outputs. Existing dated reports retain their own chronology and raw files. The selected step-10,300 policy, fitted scores and real alarm calibration are contributor-reported until their complete reports are imported; no integrated learned-recovery advantage is established.

# Validation and experiment reports

This directory contains small, persistent evidence intended for Git. Raw working runs are additionally retained under the ignored `runs/` directory.

Reports state their purpose, commands, versions/config, actual result, limits and next step. Synthetic checks, physical setup validation and learned-policy benchmarks are separate categories.

| Report | Type | Learned-policy benchmark result? |
|---|---|---|
| [2026-12-18-can-extension-complete](2026-12-18-can-extension-complete/README.md) | Full-state Can continuation to step 3,500, paired action metrics and six videos | Small baseline pilot only: original 0/3, extended 0/3; no recovery benchmark |
| [2026-12-18-recorded-policy-diagnostic-saved-run](2026-12-18-recorded-policy-diagnostic-saved-run/README.md) | Complete frozen fit/validation prediction audit | Offline diagnostics, not robot success |
| [2026-12-17-camera-alignment-saved-run](2026-12-17-camera-alignment-saved-run/README.md) | Corrected live input pilot and full action records | One unsuccessful trial per task; no recovery benchmark |
| [2026-12-16-kaggle-initial-training-complete](2026-12-16-kaggle-initial-training-complete/README.md) | Initial 1,000 updates/task and exact continuation gates | Training evidence, not manipulation success |
| `2026-12-15-core-validation/` | Original core tests and 175 synthetic episodes | No |
| `2026-12-15-simulator-setup/` | Environment, hardware, install attempts and versions | No |
| `2026-12-15-simulator-validation/` | Real Can/Square physics/camera/hold checks and failures | No |
| `2026-12-15-training-readiness/` | Dataset metadata, disk/training requirements and 23 tests | No |
| `2026-12-15-language-migration/` | English narrative migration and evidence-integrity audit | No |
| `2026-12-15-data-preparation/` | Selective extraction fixtures, 33 tests and bounded live header probe | No |

Authored narratives use English. Raw logs, captured scripts, original error output and numerical records retain their bytes. The English migration audit distinguishes translated narratives from unchanged experimental evidence. Remote CI artifacts are subject to service retention; milestone evidence is stored here as well.
