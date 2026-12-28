# Proposed bounded Can baseline extension

This specification has subsequently been implemented in [notebook 08](../notebooks/08_can_continue_compare.ipynb). See [the execution guide](CAN_CONTINUATION_NOTEBOOK.md). The proposal-time descriptions below retain the decision record. The [completed run](../evidence/2026-12-18-can-extension-complete/README.md) reached update 3,500 with improved offline precision and unchanged 0/3 live task success.

## Decision and current evidence

The [complete recorded-observation report](../evidence/2026-12-18-recorded-policy-diagnostic-saved-run/README.md) verifies nontrivial learned behavior but substantial physical errors, including poor fit windows. Can's recorded command-sign behavior is relatively consistent, so a Can-first intervention lets us inspect position/orientation learning without simultaneously changing tasks. This does not claim Can is guaranteed to succeed after more training.

This is a proposed experiment specification, not an implemented continuation notebook or an executed training run. Existing notebook 04 enforces strict configuration identity; changing its max_steps field is not a valid resume procedure.

## Intervention boundary

- Preserve the original 1,000-update best/last checkpoints and all completed pilot reports.
- Use the identical full upstream architecture, source revision, fit/validation split, camera convention, action encoding, horizon, execution slice and effective batch eight.
- Work on Can only initially. Leave Square's weights and original results as historical controls, rather than running a second simultaneous experiment.
- Proposed additional budget: **at most 2,500 optimizer updates**, with a two-hour training wall cap plus checkpoint/report finalization. Stop at either limit and clearly record partial completion.
- Continue from actual `can/last.pt` if implementing a true continuation: restore model, EMA, Adam moments, scaler, RNG/sampler and histories. Any warm start from EMA best weights with fresh Adam must be explicitly named a different experiment, not called an exact continuation.
- Introduce an explicitly recorded stage-local schedule, because the original 1,000-update cosine schedule ended at learning rate zero. A proposed starting setting is a 100-update warmup to **3e-5**, followed by cosine decay over the bounded new stage. This is an experimental choice, not a validated optimum. Keep global optimizer step and stage-local schedule step separate.
- Save the parent checkpoint digest/config/source identities and a separate stage configuration. Do not weaken the original strict-resume invariant silently. Prove serialized continuation for the new stage before long optimization.
- Retain last and best checkpoints with atomic-write/free-space checks; restrict copies to this single task. Keep environments/caches outside durable output and never overwrite the original saved training output.

## Measurements and gates

1. Evaluate the original frozen checkpoint on the existing six Can diagnostic windows and seeds as a paired reference. These examples are now known development diagnostics, not a pristine final test set.
2. Add a declared broader trajectory/phase validation panel before starting. Record selections and use it consistently across stage checkpoints. Keep final independent evaluation and calibration separate.
3. Record training and fixed-noise flow validation, but also physical generated position, rotation and gripper metrics. Inspect per-window errors and closing/opening signs; an improved average must not hide a failed phase.
4. Check metrics at bounded intervals, proposed every 500 new updates, without changing reference windows/noise. Retain complete raw rows and source identities. Select candidates under a declared rule instead of a single best-looking video.
5. For a candidate showing useful recorded-observation improvement, run a small matched-seed Can live pilot with unchanged corrected interface and control budget. Preserve the original seed as a paired control, then expand to distinct seeds only when justified.
6. If offline errors improve but live behavior remains unsuccessful, prioritize scene/controller or closed-loop analysis before another training extension. A compatible matched-state demonstration-action replay is a useful next control only after verifying legacy XML/state/joint compatibility.

No command clipping, forced grasp, task simplification or scripted motion is part of this learning intervention. Any such modification would require its own explicit experiment and interpretation. Recovery models, alarms and calibration remain gated on baseline capability.

## Operational estimate and limits

The recorded initial Can training median was approximately 1.56 seconds per optimizer update on Tesla T4; 2,500 updates would represent roughly 65 minutes of optimizer time under similar conditions. Setup, hashing, validation, inference, checkpoint writes and runtime variation are additional. This is a historical estimate, not a promised Kaggle completion time.

The original live scene is modern robosuite/MuJoCo, while demonstrations derive from a legacy environment. Additional learning does not establish scene equivalence. Keep this limitation explicit in every outcome report and do not interpret a declining offline loss as recovery success.
