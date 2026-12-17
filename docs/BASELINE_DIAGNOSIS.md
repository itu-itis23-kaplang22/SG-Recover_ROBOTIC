# Baseline diagnosis after the camera-alignment pilot

## Evidence and objective

The corrected-input pilot completed one unsuccessful 400-step trial per task. The earlier image-row error was real, but fixing it was insufficient in this small check. Current evidence does not distinguish inadequate learning, inference/normalization errors, scene/controller mismatch and closed-loop distribution shift. The goal is to separate these explanations before spending compute on longer rollouts or fitting recovery scores.

This document is a planned diagnostic protocol. Its proposed measurements have not executed.

## 1. Preserve and inspect the existing run

Keep the saved version with the actual output directory. Import the small report ZIP, including `steps.csv`, complete predicted chunks, runtime/controller manifests and checkpoint identity checks. Summarize commanded versus measured end-effector positions, orientation targets, gripper commands, tracking error and behavior around initial contact. Mark whether each field is an observation, command or derived quantity. Do not equate an out-of-range raw gripper prediction with the final applied actuator command without inspecting controller formatting.

Compare source/environment configuration with the successful demonstrations: camera names and extrinsics, task placement, robot/base transform, observation quaternion convention, absolute world action frame, controller gains, control frequency and gripper mapping. A pose-hold pass validates a limited control check; it does not establish task or scene equivalence.

## 2. Evaluate the frozen policy on recorded observations

Use the existing best EMA checkpoints, verified source, saved fit-only normalizers and unchanged trajectory split. Read held-out HDF5 RGB directly, without the live OpenGL row conversion. Keep the original two-observation history, padding, 16-action horizon and executed slice `[1:9]`.

Use a small declared set of distinct validation trajectories and phase windows rather than only adjacent windows from one demonstration. For each task, start with four distinct trajectories and two seeded predictions per window. Preserve every selection and seed. Use a separate small fit-set check only to compare fit/validation behavior; do not incorporate validation statistics into normalizers.

Record per window and aggregate:

- Position error in metres, separately for executed offsets and the full horizon.
- Rotation geodesic error in degrees after the same 6D-to-rotation conversion used at deployment.
- Gripper continuous error and sign agreement, including a closing/opening class breakdown.
- Normalized action error with position, rotation and gripper components separated.
- Constant predictions from fit-only action means and a hold-current-pose control, clearly labeled as diagnostic references.

Report mean errors and both stochastic samples. If showing best-of-two error against the demonstration, label it an oracle diagnostic: ground-truth selection is not deployable. A successful demonstration is one valid behavior, so distance from its action alone does not prove that an alternate generated plan fails.

Preserve CSV/JSON records, physical-error tables, phase/component plots, selected camera images, source/data/checkpoint hashes and an English report. This diagnostic requires inference but no new policy training or simulator rollouts.

## 3. Choose the next intervention from the measurements

| Observation | Next action |
| --- | --- |
| Poor predictions even on fit demonstration windows | Audit checkpoint loading, normalization, action decoding and inference settings; use a small controlled overfit experiment if implementation checks pass. |
| Reasonable fit behavior but poor held-out predictions | Investigate undertraining/generalization and select a bounded continuation budget with broader held-out monitoring. |
| Reasonable recorded-observation predictions but failed live control | Prioritize scene/control/state alignment and closed-loop shift; inspect command tracking and contact behavior before changing weights. |
| Increasing training improves offline errors but not manipulation | Revisit simulator compatibility and closed-loop behavior; do not treat declining flow loss as sufficient evidence. |

These are diagnostic priorities, not mutually exclusive causal conclusions. A matched-state replay of recorded successful actions is valuable for testing the simulator interface, but only after validating the legacy XML, joint layout and state dimensions. Do not load legacy MuJoCo state arrays blindly into a different modern scene, or call an unmatched reset a replay.

## 4. Continue training only with a measurable gate

The initial stage was 1,000 optimizer updates per task at effective batch eight: approximately 8,000 sampled windows versus 17,470 Can and 22,974 Square fit windows. This is less than one nominal pass over the window inventory; random sampling is not literal epoch coverage. It was an initial feasibility budget, not demonstrated convergence.

If the diagnosis supports more training, resume from the actual `last.pt` state with its optimizer, EMA, scheduler and RNG records. Verify source/data/config compatibility and explicitly record any schedule extension; the original exhausted 1,000-step schedule must not silently become a new continuation experiment. Choose one task first, retain the original baseline and compare checkpoints on the same declared held-out diagnostics and matched pilot seeds. Expand the trial set only after the intervention shows useful behavior.

## 5. Resume the recovery research

Once baseline manipulation capability and interface compatibility are demonstrated, freeze policy/encoder, fit logpZO/RND on fit data, collect independent successful calibration rollouts and evaluate robot-only rewind/candidate ranking against matched-budget controls. Recovery should not be used to conceal an unvalidated baseline or a systematic coordinate error.
