# 3. Scores and alarm

Can scores learned only from successful demonstrations tell when to recover, and which action to take? The alarm works well. The selection score is weak, and we knew this before the main comparison.

| | Alarm score (logpZO) | Selection score (RND) |
|---|---|---|
| Looks at | the scene | the scene and an action |
| Corrupted input is separated from new demonstrations (AUROC, 1 is best) | 1.000 | 0.961 |
| New demonstrations are separated from training ones (AUROC, 0.5 is best) | 0.632 | 0.998: it memorized part of the training data |

For the alarm, the unchanged policy ran until 200 runs had succeeded. The first 100 give the normal curve of the score, the other 100 its allowed width (q = 4.686). In the main comparison, with the policy alone, the score crossed the threshold in all 72 failed disturbed runs and in 1 of 33 successful undisturbed runs. With the raised camera it also crossed it in 17 of 22 successful runs.

For the selection, among eight proposed actions, the one with the lowest RND score was 2.77 cm away from the demonstration, a random one 2.95 cm, and the best possible one 1.82 cm. RND recognized an action shifted by 5 cm in 89.7% of the cases and so narrowly missed our 90% criterion.

| Notebook | Purpose |
|---|---|
| [09_fit_score_models](notebooks/09_fit_score_models.ipynb) | Fit both scores |
| [13_calibrate_can_alarm](notebooks/13_calibrate_can_alarm.ipynb) | Calibrate the alarm and test the ranking |

Definitions, settings and fingerprints are in the [score guide](guides/SCORE_MODELS.md). The calibration rules were fixed in advance in [decision 0006](../../docs/decisions/0006-can-only-and-alarm-calibration.md).
