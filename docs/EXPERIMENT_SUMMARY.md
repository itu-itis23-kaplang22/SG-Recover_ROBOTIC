# What was done and what came out of it

Updated December 28, 2026. One entry per experiment: the question, the work, the result and what it does or does not show. Linked reports hold the raw evidence. "Contributor-reported" means that Büşra's records give the result, but the full output has not been imported here.

## In short

- **Works:** both tasks have a usable policy, a fitted alarm and fitted ranking scores. The physical robot-only rewind works.
- **Not yet shown:** whether SG-Recover improves success. No recovery comparison result has been imported yet; the main one is notebook 20.
- **Expect a small effect from ranking:** RND picks only slightly better actions than random choice.

## Can

| Experiment | Question and work | Result | Reading |
| --- | --- | --- | --- |
| Initial training and continuation, notebooks 04-08 | Can the image policy learn the task? Trained to step 3,500 | 0/3 live successes ([report](../reports/2026-12-18-can-extension-complete/README.md)) | Offline error improved, but the robot still failed |
| Demonstration replay, notebook 11 | Is the simulator the problem? Replayed human commands | 3/3 succeeded ([report](../reports/2026-12-23-can-replay-diagnostic/README.md)) | The tested interface works, so the policy was the weak part |
| Matched starts, notebook 12 | Human commands and the step-3,500 policy on the same starts | Human 3/3, policy 0/3 ([report](../reports/2026-12-23-can-matched-policy/README.md)) | Confirms that the old policy was too weak |
| Faster training, notebook 10 | Larger batches, weights chosen by live success | **17/20** fresh starts, 5/20 for the old weights (contributor-reported, [decision](decisions/0005-fast-can-training.md)) | A usable Can policy at step 10,300 |
| Score fitting, notebook 09 | Fit the alarm score (logpZO) and the ranking score (RND) | logpZO separates shuffled inputs (AUROC 1.000); RND validation-versus-fit AUROC 0.998 (contributor-reported, [details](SCORE_MODELS.md)) | The alarm score behaves as intended; RND memorised part of its data |
| Ranking check, notebook 13 | Does RND choose better actions than random? | 2.77 cm error against 2.95 cm at random; 1.82 cm was possible (contributor-reported) | A real but small advantage |
| Alarm calibration, notebook 13 | Run the policy until 200 successes, then set the threshold | 200 successes in 235 attempts, 85.1%; all 35 failures alarmed (contributor-reported) | The Can alarm is ready; false alarms on new runs are not measured |
| Physical rewind, notebook 14 | Can the robot return alone, without resetting objects? | 30 steps, final error about 0.106 mm ([report](../reports/2026-12-23-physical-rewind-complete/README.md)) | The movement works; no learned policy was involved |
| Full integration, notebook 15 | Policy, alarm and seven methods together, no disturbance | 14/14 succeeded, no alarms or rewinds ([report](../reports/2026-12-27-real-recovery-nominal-pilot/README.md)) | The parts fit together; recovery was never triggered |

## Square

| Experiment | Question and work | Result | Reading |
| --- | --- | --- | --- |
| Training and confirmation, notebook 18 | Continue the step-1,000 policy to step 13,888 | **10/10** fresh starts, 0/10 for the old weights ([report](../reports/2026-12-27-square-baseline-confirmation/README.md)) | A usable Square policy |
| Score fitting, notebook 18 | Same two scores, fitted for Square | RND validation-versus-fit AUROC 0.994 ([report](../reports/2026-12-28-square-scores-calibration/README.md)) | The same memorisation as in Can |
| Alarm calibration, notebook 18 | Run the policy until 200 successes | 200 successes in 256 attempts, 78.1%; 43 of 56 failures alarmed ([report](../reports/2026-12-28-square-scores-calibration/README.md)) | The alarm is ready but weak late in a run, because one unusual success widened its threshold |

No Square recovery comparison exists. Square therefore supports the policy and alarm results, not a claim about recovery.

## Problem found: two disturbances did not act as intended

Büşra replayed recorded commands and found that the original object displacement at step 48 moved a can that was already held, and that the four-step gripper opening never dropped it. Results for these two conditions from the original notebooks 17 and 19 must not be used. The displacement now happens at step 24. The gripper opening lasts eight steps; notebook 20 also waits until the can is really held. Nominal, camera-shift and initial-pose-shift conditions are not affected. [Timing revision](TIMING_REVISION.md).

## Main comparison: completed on December 28, 2026

On 40 paired starts, SG-Recover was not better than blind retry or random choice in any condition. A small follow-up that opens an empty gripper during the rewind helped all methods. The parameter ablations are complete too. [Final results](../reports/2026-12-28-can-corrected-comparison/README.md). The plan below and "Not yet shown" above were written before these runs finished.

### Plan before the runs

| | |
| --- | --- |
| Question | Does score-guided recovery succeed more often than blind retry and random choice? |
| Notebook | 20, `MODE='main'`: seven methods, five conditions |
| Split | Büşra: planned starts 56000-56024. Gonca: starts 56025-56049, [notebook](../notebooks/20_can_main_gonca.ipynb) |
| Size | Up to 1,750 episodes; the five-hour limit may leave fewer. Report the starts actually completed |
| Why not notebook 17 | It has five starts per condition. Even if all five favoured one method, the exact McNemar p-value would be 0.0625 |

Parameter ablations (number of candidates, failure penalty, checkpoint age, early abort) belong to notebook 19 or notebook 20 `ablations`. No result has been imported.

## Limits to state in the final report

1. Recovery is tested on Can only, although the proposal planned both tasks.
2. The sample is smaller than the planned 100 starts per condition.
3. RND memorised part of its training data on both tasks.
4. One policy training seed per task.
5. The alarm's 5% guarantee covers successful runs of the unmodified policy, not runs after a rewind or under a disturbance.
6. The initial pose shift has not been shown to lie outside the training range.
