# Decision 0004: Fitting logpZO and RND on the frozen policy

Date: December 21, 2026. Status: Can fitted on a T4 on December 24; Square waits for a final policy.

## Context

FAIL-Detect fits its scores on features exported from the trained policy over its training demonstrations, using fp32 and 200 epochs. SG-Recover must keep demonstration fitting, calibration and evaluation separate. Its policies were trained on a 160/40 trajectory split, and project GPU time is limited before the December 30 presentation.

## Decision

1. **Fit-only data.** Fit both scores on the 160 fit trajectories only. Use the 40 validation trajectories only for held-out losses and scores. This matches the proposal and the policy's own split.
2. **Upstream architecture, losses and score reductions unchanged.** This includes RND as the sum of per-step L2 distances and logpZO's padding into rows of 10. Where the proposal's notation differs, upstream wins and the difference is documented in [score models](../../experiments/3_scores/guides/SCORE_MODELS.md).
3. **fp16 autocast with gradient scaling for training only.** Feature extraction and all scoring run in fp32. A real-size logpZO step took 4.2 s on CPU, and the T4 runs fp16 much faster than fp32. NaN or inf losses abort the run instead of being skipped.
4. **One bundle per task, bound to one policy checkpoint hash.** Loading against a different policy fails.
5. **Seeded RND target.** The random target is part of the fitted model and is saved in the bundle; the seed only makes reruns reproducible.

## Consequences

- The scores are not an exact reproduction of FAIL-Detect's fp32, all-demonstrations fit. Detector numbers are reported as this project's measurements.
- Scores must be refitted whenever a task's final policy changes. Since December 24 the Can candidate is notebook 10's step-10,300 policy.
- Added December 24: the bundle records the policy's live-test settings, and candidates are sampled with them.
- The Can fit kept the upstream 200 epochs. RND partly memorised the fit windows (validation vs fit AUROC 0.998), so its absolute values on fit windows are not used as a reference. See [the results](../../experiments/3_scores/guides/SCORE_MODELS.md#can-results-december-24).
- Sanity AUROCs check the fitted functions, not failure detection; detection needs labeled live rollouts and calibration.
