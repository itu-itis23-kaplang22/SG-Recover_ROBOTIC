## Later owner scope update

The owner explicitly requested reopening Square and the remaining parameter experiments before final reporting. [Decision 0007](0007-reopen-square-and-parameter-experiments.md) records the new work. The earlier Can-only recommendation below is historical, not evidence that the owner approved omitting Square. The already completed Can calibration rules/results remain unchanged.

# Decision 0006: Can-only experiments and alarm calibration for runs of different lengths

Date: December 24, 2026. Status: Can-only scope chosen by Büşra; Gonca's agreement is pending. Alarm calibration and the ranking check ran on December 24, after these rules were fixed; see Results.

## Can only

The final experiments use Can. Square becomes future work: it has no working policy, and there are six days until the presentation. This departs from the proposal and must be stated in the report. With Can alone, the primary analysis has 12 McNemar tests (four disturbances, three comparisons) instead of 24.

**Proposed, not decided:** a smaller first grid of five methods (policy only, blind retry, random K, SG-Recover, failure-aware), three conditions (nominal, object displacement, gripper opening) and 50 paired starts, 750 episodes in total. This is below the proposal's 50-seed fallback for all methods and conditions. It must be agreed and fixed before the main runs start.

## Alarm band

Successful runs end at different times, so their score curves have different lengths. Rules, fixed before collecting any calibration run:

1. **One score per replan** (every eight control steps) until the run succeeds.
2. **No padding.** The mean and scale at a replan use only shape runs still going at that point.
3. **At least 20 runs.** Where fewer than 20 of the 100 shape runs are still going, the last supported mean and scale are held.
4. **Each calibration run gives its largest normalized excess over its own replans.** The threshold uses the usual split-conformal rank with alpha 0.05.
5. **Runs are used in seed order**, from seed 20000: the first 100 successes set the shape, the next 100 the width. Collection stops only when the seeds finished without a gap contain 200 successes, so quick successes are not favoured.
6. **Failed runs never enter the fit.**

A future successful run of the unmodified policy is judged by the same rule, so its chance of a false alarm is at most 5% on average, whatever mean and scale the shape runs give. This does not hold after a rewind or under a disturbance. The held tail affects how sensitive the alarm is late in a run, not this guarantee.

## RND ranking check

Two verdicts were fixed before looking at the results, on held-out demonstrations:

- **Rejects clearly wrong chunks:** the demonstrated chunk scores lower than a chunk from another demonstration, and lower than itself moved by 5 cm, in at least 90% of windows each.
- **Picks closer candidates than random:** among eight policy samples, the lowest-scoring one is closer to the demonstrated positions than a random one, with the whole 95% interval below zero (bootstrap over trajectories).

The recovery experiment uses RND in either case, as proposed. A negative check predicts that ranking may not help, and is reported.

## Results

- **Rejects clearly wrong chunks: not passed.** 98.9% against other demonstrations, but 89.7% against the 5 cm shift (limit 90%).
- **Picks closer candidates than random: passed**, by 0.19 cm (0.13-0.25), about 17% of the possible gain.
- **Band fitted** from 200 successes in 235 attempts, without errors.

Details and limits are in [score models](../../experiments/3_scores/guides/SCORE_MODELS.md#rnd-ranking-and-alarm-calibration-december-24).

**Effect on the proposed grid (still not decided).** Runs are much faster than assumed: 235 took 40 minutes with four workers. Assuming a run that uses the whole 400-step budget takes about 26 s of session time (scaled from the average here), the proposal's fallback for Can (seven methods, five conditions, 50 starts: 1,750 runs) needs at most about 13 GPU hours, before the extra cost of recovery, which has not been measured. This fits Kaggle's 30 hours per week, so the smaller 750-run grid is no longer needed to save computing time. Time to build and test live recovery is now the main limit.

## Consequences

- Calibration uses the policy's live-test settings (20 sampler steps, demonstrations' look) and the adapter recovery will use. Changing the policy, scores or settings requires new calibration.
- The band covers 400 control steps in the format the recovery engine already reads.
