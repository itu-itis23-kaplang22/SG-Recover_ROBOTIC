# 6. Square task

Does the approach carry over to a second task, placing a square nut on a peg? The policy, both scores and the alarm are ready. The recovery methods were **not** compared on Square, because these parts were finished only on December 28.

| Step | Result |
|---|---|
| Policy (step 13,888) on ten new starts | 10/10, starting weights 0/10 |
| Policy in calibration runs | 200 of 256 (78.1%, 95% interval 73-83%) |
| Alarm score: corrupted input separated from new demonstrations | AUROC 1.000 |
| Selection score: new demonstrations separated from training ones | AUROC 0.994, so it memorized part of the data, as for Can |
| Alarm calibration | q = 4.452; 43 of 56 failed runs raised the alarm |

Live success kept rising from 2 to 8 of 10 selection starts after the error on recorded data had stopped improving. The alarm is weaker than for Can, because one unusual successful run widened the threshold late in the task. We kept that run: removing it after seeing its score would break the calibration rule.

| Notebook | Purpose |
|---|---|
| [05_square_only_pilot](notebooks/05_square_only_pilot.ipynb) | First live test (0/3) |
| [18_square_training_pipeline](notebooks/18_square_training_pipeline.ipynb) | Training, confirmation, scores and calibration |

Reports: [policy](evidence/2026-12-27-square-baseline-confirmation/README.md), [scores and alarm](evidence/2026-12-28-square-scores-calibration/README.md). Guides: [pipeline](guides/SQUARE_PIPELINE.md), [export](guides/SQUARE_REPORT_EXPORT.md).
