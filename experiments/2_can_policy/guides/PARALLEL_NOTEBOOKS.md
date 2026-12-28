# Two independent follow-ups after notebook 12

Run these as separate private Kaggle notebooks. Notebook 13 needs the learned policy, while notebook 14 is independent and can run on CPU at the same time. Both create report ZIPs before optional previews, including handled setup/process failures. Neither starts training. Büşra separately owns Can training.

| Notebook | Accelerator | Inputs | Report ZIP |
| --- | --- | --- | --- |
| [13: appearance comparison](../notebooks/13_can_appearance_comparison.ipynb) | GPU T4 x2 recommended; one GPU works sequentially | Prepared SG-Recover Demonstrations + full saved SG-08 output with Can best.pt/checkpoints.json | sg-recover-can-appearance-report.zip |
| [14: physical rewind component](../../4_rewind/notebooks/14_physical_rewind_probe.ipynb) | None / CPU | None | sg-recover-physical-rewind-report.zip |

Turn Internet on, import the selected notebook, and use **Save Version / Save & Run All once**. Keep the saved output version. Do not launch an interactive duplicate. The small SG-08 report ZIP is not a model input; attach the actual saved notebook output. Notebook 12 output is not required by either notebook.

## Notebook 13: a controlled appearance intervention

This keeps the full notebook-12 baseline implementation and verified isolated Python 3.12 / Torch 2.6 runtime pins, the exact step-3,500 EMA checkpoint, matching fit starts, controller, action conversion, FP32 and 100-step live sampler. The two appearance workers use identical policy-noise schedules. With two visible GPUs they run in separate processes with distinct CUDA visibility and cache paths; one GPU runs them sequentially to avoid two models sharing the device.

The recorded appearance uses Büşra's `demo_look.py` from reviewed contributor commit `11b898f`, without rewriting her patch: wood-tiles floor, cream-plaster wall texture and the two world lights recognized in the source demonstrations. The source file is retained verbatim as a dependency, with provenance in the notebook. Training/evaluator files owned by Büşra are not modified by this follow-up. The contributor branch also reports a passed T4 smoke in its work log; its raw GPU report has not been independently imported here.

The construction audit records actual XML supplied through the environment compilation hook. Only the two texture-file attributes and world-level lights are allowlisted; all other XML fields, including cameras, joints, bodies and object materials, must have the same structural signature. The texture bytes and hashes are preserved. Each appearance repeats three human-command replays, all recorded-input interventions and three frozen-policy live episodes. Cross-appearance human-replay state traces must agree within 1e-8 for the checked numeric fields. These checks support a controlled intervention; they do not prove universal equivalence of all simulator behavior.

Both complete outputs remain available even if one worker fails. A completed paired result requires both full diagnostics, matching nonvisual construction signatures and passing replay traces. The root report/table/figure compare successes, grasped episodes and physical predicted-action errors. Full per-camera image comparisons, original predictions, telemetry and 18 videos are retained under the two appearance folders. Visual similarity alone does not prove successful grasping or explain all residual errors. The three fit starts are debugging controls, not a held-out benchmark.

## Notebook 14: physical adapter and rewind wiring

`LiveRecoveryEnvironment` connects the actual simulator scene to the existing recovery engine. It preserves the checked factory start, converts normalized 10D actions to physical 7D commands once, uses grip-site orientation for absolute controller poses, maintains the policy's two-frame body-quaternion history and rebuilds that history after rewind. Every physical step requires one cumulative schedule call, including rewind steps. Explicit workspace bounds reject out-of-range commands. No object-state or whole-simulator restore operation is available in the adapter.

The first probe moves the hand laterally by 3 cm, then executes the proposal's 5 cm lift/traverse/return path with ten steps per leg and twenty settling steps. It records actual robot and Can trajectories; a return error below 1 cm is a component threshold, not manipulation success. The second probe runs the actual engine with a **scripted** third-monitor alarm, identity action scaling, hold-action generator and constant test band. It checks one 30-step rewind within an 80-step cumulative budget. No learned policy, real failure score or fitted CP band is used. These controlled stand-ins are explicitly flagged in the report; a pass must not be quoted as calibrated or learned recovery success.

Source Can metadata is embedded from the verified notebook-12 report. The adapter's production caller must supply the frozen policy's real action unnormalizer and observation tensor conversion, trained scores, fitted band and validated disturbance schedule. This probe implements nominal operation only. The four perturbed conditions, learned recovery comparison and full benchmark remain later work.

## Validation and preservation

CPU unit checks cover allowlisted XML changes, refusal of altered physical fields, missing/mismatched replay records, incomplete outcome labeling, per-GPU process separation, controller/body frames, single denormalization, cumulative budget/schedule checks, no reset/object rewind, fresh observation histories and the real engine's scripted rewind accounting. Notebook syntax, embedded sources and archive-after-failure paths are checked separately from cloud execution. Notebook 14 subsequently passed its real Kaggle physical component probe: approximately 0.106 mm return error and one 30-step rewind inside an 80-step scripted-engine budget. [Verified report](../../4_rewind/evidence/2026-12-23-physical-rewind-complete/README.md). Notebook 13 appearance results remain pending; learned recovery performance remains unmeasured.

Keep earlier notebook-11 and notebook-12 results unchanged. Do not fit scores to a newly trained policy until it is selected and frozen; its encoder and checkpoint identity differ from this controlled baseline. A negative appearance result still narrows the cause and does not erase the adapter work.
