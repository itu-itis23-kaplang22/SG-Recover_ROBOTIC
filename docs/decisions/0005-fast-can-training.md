# Decision 0005: Train Can at the official batch size and select by live success

Date: December 23, 2026. Status: implemented and run on December 24. Can succeeded in 17 of 20 confirmation starts, compared with 5 of 20 for the starting weights (see the [work log](../history/WORK_LOG.md)).

## Context

After 3,500 updates of eight windows each, the Can policy has seen its 17,470 fit windows about 1.6 times. The official recipe is 800 passes. The policy attempts the full pick, lift and carry but misses the can by a few centimetres, and live success is 0/3. Undertraining is the most likely cause. A mismatch between the demonstrations' simulator and ours has not been ruled out. The old trainer reads one window at a time from disk, at about 7 windows per second on a T4.

## Decision

1. **Check the simulator first.** Replay ten recorded demonstrations without a policy. Only a usable result allows the long run. A mismatch, an inconclusive result or a crashed check skips training and still saves a report.
2. **Keep the policy, loss, normalizer, split and windows unchanged.** Start from the step-3,500 averaged weights with a new optimizer.
3. **Use the official batch size (64), learning rate (1e-4), warmup (500) and weight averaging.** Keep all images in GPU memory. Additions to the official recipe: fp16 and gradient clipping at 1.0.
4. **Decay the learning rate over the time budget** (8 hours by default), so the schedule always finishes within a Kaggle session.
5. **Select weights by live success**, then lifts, then grasps, on ten fixed starts (seeds 10000-10009). Recorded-data error improved in notebook 08 without any live success, so it is logged but not used for selection.
6. **Report the result on twenty other starts** (seeds 11000-11019). The selection score is biased upward. Calibration (20000+) and evaluation (50000+) seeds stay unused.
7. **Sample actions with 20 integration steps and without the density estimate.** Neither logpZO nor RND uses that estimate. The run reports the action error at 10, 20 and 100 steps.
8. **Render only the frames the policy sees**, two of every eight.
9. **Run a short smoke test on the T4s before the long run.** It covers the replay, memory, speed, a checkpoint save, a reload that continues from it, and live tests. Its weights are deleted.
10. **Save a resumable checkpoint every 15 minutes**, also in the middle of a pass over the data.
11. **Count only updates that were really applied.** When fp16 gradients overflow, the update is skipped; the step count, warmup and averaged weights do not advance. Skipped updates are logged, and twenty in a row stop the run.
12. **Compare with the starting weights** on the same twenty confirmation starts.
13. **Run live tests with the demonstrations' floor, walls and lights** (`demonstration_look`, on by default). robosuite 1.5.1 draws the scene differently, so the policy saw images unlike its training data. Only these visual elements change; physics and starts stay identical. The replay check records whether each demonstration really uses this look.

Items 9 to 12 and the stricter first item were added after Gonca's review on December 23.

## Consequences

- Decision 7 changes the policy's sampler. Calibration, evaluation and score use must keep the same number of steps as the chosen policy's tests.
- Live results here are not directly comparable with the 100-step, default-look results of notebooks 05-08 and 12. The starting weights are therefore tested again under the same conditions (item 12).
- Score models must be fitted again on whichever weights are chosen.
- Square waits until Can succeeds at least sometimes.
