# PR 2 review: fast Can training

Reviewed commit: `d3e140a205ba37fc6687df2eb9fa16ea390eb526` (Büşra Şahin). This is a bounded review of the available PR implementation, not verification of the server-side merge status or approval of an eight-hour GPU run. No training code was changed during this review.

## Assessment

The change addresses several real bottlenecks: cached uint8 frames, larger effective training batches, a sampler without the unused density pass, selective rendering, demonstration replay, grasp/lift/contact progress, live checkpoint selection and separate confirmation seeds. The original network/data representation remains in use.

The first run is explicitly a **warm start from notebook 08 best EMA weights with a fresh optimizer**, rather than an exact continuation of notebook 08. Thus best.pt plus matching metadata is the correct weight input for that first run; notebook 08 last.pt is not required by this implementation. New fast-trainer last.pt can retain its optimizer/EMA/scaler for subsequent stages, subject to the limitations below.

Recommendation: address the control-flow/persistence issues, run a short full-size T4 canary, and inspect real human replay results before the default long job. This review does not establish that the new policy will manipulate successfully.

## Findings

### P1 — An inconclusive replay still permits the default eight-hour training job

In [build_fast_can_notebook.py, lines 132–135](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC/blob/d3e140a205ba37fc6687df2eb9fa16ea390eb526/scripts/build_fast_can_notebook.py#L132), only `simulator_mismatch` stops training. Missing states/XML, mismatched starts or a replay-process failure become `inconclusive` and continue. That leaves the unresolved data/simulator question open while spending the long GPU budget.

Conversely the mismatch branch raises an uncaught notebook error before the later archive cell. Saved execution can therefore stop without creating the small replay report ZIP, repeating a failure pattern encountered in earlier notebooks.

Confirmed locally by executing the existing replay cell with a temporary summary and a stubbed process: inconclusive returns normally; mismatch raises; usable returns normally. No simulator or model was executed.

**Requested change:** record an explicit replay status, skip training by default unless the replay gate passes, and always continue to report/ZIP finalization. An override should be explicit. Replay validity should also record/check object pose, orientation, gripper configuration and relevant scene geometry; currently [replay_demonstrations.py line 43](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC/blob/d3e140a205ba37fc6687df2eb9fa16ea390eb526/scripts/replay_demonstrations.py#L43) declares validity from end-effector position alone.

### P1 — Long gaps and incomplete continuation state can lose substantial work

[train_can_fast.py](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC/blob/d3e140a205ba37fc6687df2eb9fa16ea390eb526/scripts/train_can_fast.py#L247) defaults to a 60-minute last-checkpoint interval, with checks at epoch boundaries. The normal path saves at the end; the exception finalizer writes tables but does not save a new resumable checkpoint. Early failure can leave no fast-trainer last.pt; later failure can lose substantial updates since the last save.

The last state contains model/EMA/Adam/scaler and EMA age, but no Python/NumPy/Torch/CUDA RNG states or data-permutation generator state. Resume reseeds the generator from the parent step. This is continuation under a new random stream/schedule, not exact serialized-next-update restoration.

**Requested change:** save an early valid checkpoint, shorten periodic saves (for example 5–10 minutes), retain explicit valid-update boundaries and preserve sampler/RNG state if exact continuation is intended. Document any deliberate new-stage randomness. Maintain atomic writes/disk reserves and do not save partially accumulated gradients after failure.

### P2 — Skipped AMP optimizer updates still advance EMA and the step counter

In [train_can_fast.py lines 184–185](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC/blob/d3e140a205ba37fc6687df2eb9fa16ea390eb526/scripts/train_can_fast.py#L184), `GradScaler.step` is followed unconditionally by EMA and stage-counter updates. The code itself anticipates overflow skips. When an optimizer step is skipped, EMA age and reported optimization updates still advance.

**Requested change:** detect skipped steps, update EMA/optimization counters only on actual optimizer updates, and separately count processed batches/windows. Add a forced-overflow regression. This is a conditional correctness issue; no actual GPU overflow was observed in this review.

### P2 — The selected 20-step sampler is not automatically preserved by the later score adapter

Notebook 10 selects/validates using `sampler_steps=20`, a declared change from the earlier 100-step policy sampler. The existing `load_policy` builds the original YAML's 100-step sampler; `FrozenScoreModels.sample` calls that policy's `predict_action`. The new metadata contains the sampling setting, but that downstream path does not apply it automatically.

**Requested change:** persist/enforce the chosen sampler setting through policy loading, live confirmation, calibration and recovery sampling. Compare the original step-3,500 checkpoint at 20 and 100 integration steps before interpreting effects of training alone. Earlier notebook-08 live results are not a matched sampler control for notebook 10.

### P2 — Completed training can be reported with no successful final confirmation phase

The final [training status assignment](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC/blob/d3e140a205ba37fc6687df2eb9fa16ea390eb526/scripts/train_can_fast.py#L349) is `completed_stage` even when live evaluation is unavailable or confirmation fails and leaves `confirmation=None`. Preserving trained weights is correct, but training completion and policy validation need distinct readiness states.

**Requested change:** retain a trained-but-unconfirmed status/flag and block any automatic final-policy/score-fitting recommendation until the declared confirmation evidence is present and adequate. A relative best checkpoint can still have zero successes.

## Local validation boundary

The 17 new fast-training tests were discovered: **8 passed, 9 skipped, zero failures** in the available Python 3.10 environment. Torch-dependent cache/EMA/sampler/real-policy tests were skipped because Torch is unavailable here. The contributor reports 94 tests across separate CPU environments, reduced-policy smoke execution and scripted same-version demonstrations. That report explicitly says GPU execution and human-demonstration replay have not occurred.

Accordingly neither full 278M-parameter batch-64 T4 memory use nor real human replay compatibility has been verified here. A 10–15-minute optimization canary should check memory, finite gradients, actual update/EMA counters, first checkpoint write/read and evaluator completion. Setup/replay/final evaluation add time. A short canary is an infrastructure check, not a successful policy-quality experiment.

## Recommended order

1. Address replay control-flow/report finalization and checkpoint persistence before a long saved run.
2. Inspect one real human replay's stored/live starts and named-state mapping; then expand to the declared replay set. Keep any inconclusive result explicit.
3. Run the short full-size T4 canary with recorded before/after sampler settings and successful checkpoint recovery.
4. Assign one person to the bounded Can training run and keep independent confirmation seeds untouched by checkpoint selection.
5. Review actual confirmation success, grasp/lift timing and failure records. Fit notebook-09 scores only after choosing/freezing a usable policy and enforcing its sampling configuration.

Original step-3,500 evidence remains the control. No new GPU job, dataset download or branch merge was performed by this review.
