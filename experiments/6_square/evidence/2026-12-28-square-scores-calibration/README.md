# Square score fitting and alarm calibration completed

Final notebook-18 report from run `20261227T172609426929Z`, imported December 28, 2026. It extends the [Square baseline report](../2026-12-27-square-baseline-confirmation/README.md): same policy (step 13,888), no retraining. All 1186 inventory entries and 31 runtime-source hashes match. Refitting the band from the archived per-rollout scores reproduces `band.npz`.

## What was done, step by step

Notebook 18 ran on Kaggle with two T4 GPUs. Each stage had to pass before the next one started.

| Step | What was done | Result | What it means |
| --- | --- | --- | --- |
| 1. Simulator check | Five recorded human demonstrations were replayed | 5/5 succeeded | The simulator is usable for Square |
| 2. Policy training | Continued from step 1,000 with batch 64; live tests on ten selection starts during training | 12,888 updates in about 57 minutes; stopped early at the preset 8/10 selection success | The policy learned the task well below the two-hour limit |
| 3. Fresh confirmation | Old and new weights on the same ten unseen starts | New **10/10**, old **0/10** (exact McNemar p = 0.002) | A real improvement, but only ten starts |
| 4. Score fitting | logpZO (alarm) and RND (action ranking) fitted on the frozen policy, 200 epochs each | Completed in about 3 hours | See the score table below |
| 5. Alarm calibration | The unmodified policy ran until 200 rollouts had succeeded; first 100 set the curve, next 100 the threshold | 200 successes in 256 attempts, no errors | A Square alarm band now exists |

### How the policy improved during training

| Training step | Live success | Lifted | Grasped | Held-out error |
| --- | --- | --- | --- | --- |
| 1,000 (start) | 0/10 | 2/10 | 4/10 | 0.108 |
| 3,148 | 1/10 | 5/10 | 7/10 | 0.045 |
| 5,296 | 2/10 | 5/10 | 5/10 | 0.040 |
| 7,444 | 5/10 | 6/10 | 7/10 | 0.041 |
| 9,234 | 5/10 | 8/10 | 9/10 | 0.041 |
| 11,024 | 7/10 | 9/10 | 10/10 | 0.042 |
| 12,456 | 8/10 | 8/10 | 10/10 | 0.044 |
| 13,888 (selected) | 8/10 | 8/10 | 10/10 | 0.046 |

Held-out error stopped improving near step 5,300 and then rose slightly, while live success kept rising from 2/10 to 8/10. Offline error alone would have picked a much weaker policy. These ten starts were used to choose the weights, so they are not an independent test; step 3 is.

## Scores

| Check (Square, 200 epochs each) | AUROC |
| --- | --- |
| logpZO: validation vs fit | 0.689 |
| logpZO: shuffled features vs validation | 1.000 |
| RND: validation vs fit | **0.994** |
| RND: mismatched pairs vs validation | 0.968 |

RND separates held-out demonstrations from fit demonstrations almost perfectly, so it memorised part of the fit data, as it did for Can. These checks are not failure-detection accuracy, and no ranking test was run for Square.

## Alarm calibration

| | |
| --- | --- |
| Attempts / successes / failures / errors | 256 / 200 / 56 / 0 |
| Success rate | 78.1% (95% Wilson 72.7-82.8) |
| Control steps to success | median 151, 95th percentile 239, maximum 338 |
| Band quantile (alpha 0.05) | 4.452 |
| Supported control steps | 176; later steps hold the last values |
| Collection time | 69 min |

The success rate comes from fresh starts in seed order from 45000 and is a better estimate than the 10/10 confirmation alone.

Of the 56 failed rollouts, 43 raised an alarm (39 within the supported steps; median first alarm at step 80) and 13 never did. Failures were not used for fitting. This is not detector accuracy: the false-alarm rate on separate successful rollouts has not been measured.

## Limitation: one unusual success widens the band

Shape rollout 45074 succeeded although its score jumped at about step 120 and peaked at 683. It inflates the scale there, and the threshold rises from about 144 to 313 at step 120 and to about 595 by step 160. Late alarms are therefore hard to trigger. As a sensitivity check only, omitting that rollout would give a threshold of about 158 instead of 595 at step 160 and alarms on 50 instead of 43 of the 56 failures. **The prespecified band is kept unchanged**; removing a successful rollout after seeing its score would break the calibration rule.

## Not included

- No Square recovery comparison has been run. This completes the Square policy, scores and band only.
- The archive has no videos, because the embedded filter omitted them ([export repair](../../guides/SQUARE_REPORT_EXPORT.md)).
- Weights are outside Git: policy SHA-256 `11378d5761638113de3daa9717df797f836f9c00aa526a64ce64b74455a853f9`, scores `ac6ba6238d012b785b120da2d04ca0f806795536fd67049c8e24a3b47629dec2`, band `f5c9b3a18d051bb65528786f38d798599a00ea45d0ef4df5628ac5ef70b28c47`.
- `calibration/episode-records.jsonl` joins the original per-seed JSON records; 2 of its 258 records finished after the stopping point and were not used.

[Verification](verification.json), [calibration summary](calibration/summary.json), [band figure](calibration/band.png), [score summary](scores/square/summary.json), [original inventory](archive-inventory.json).
