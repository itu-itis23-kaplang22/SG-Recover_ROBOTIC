# Frozen-policy follow-up after successful human replay

Notebook 11 replayed `demo_176`, `demo_152` and `demo_35` successfully (3/3) from checked named-state starts. This established a usable control in those conditions, not learned-policy success. [The verified report](../evidence/2026-12-23-can-replay-diagnostic/README.md) preserves the evidence.

## Gonca's next Kaggle run

1. Import [notebook 12](../notebooks/12_can_matched_policy_comparison.ipynb) into a private Kaggle notebook.
2. Set GPU T4 x2 and Internet on. Only GPU 0 is used; one compatible GPU also works. CPU is insufficient for this full-policy diagnosis.
3. Attach exactly one prepared **SG-Recover Demonstrations** Dataset and the **full saved output of notebook 08** containing `artifacts/can/best.pt` and `checkpoints.json`. Do not attach only its report ZIP. No local checkpoint download is needed.
4. Keep defaults and use **Save Version / Save & Run All once**. Do not also start a duplicate interactive run.
5. Download **sg-recover-can-matched-policy-report.zip** from the finished saved version's Output. Keep the output version and share the ZIP for interpretation.

The exact baseline checkpoint is pinned to SHA-256 `da151b03703763f29bff407b246b52c8750fa7a232c076b25310d86812f71595`, step 3,500. Dataset, split, metadata and upstream source identities are checked before inference. This workflow never creates an optimizer, updates EMA or trains a model; Büşra's fast Can training remains separate. Its eventual selected checkpoint will require a separately identified evaluation, not silent replacement here.

## Experimental controls

- The three human-action controls must complete, match their starts and succeed before policy inference proceeds. Robot/gripper/Can qpos and qvel use the notebook-11 mapping; other objects and controller hidden state are not fully reconstructed.
- The same first-frame starts and simulator seeds are used for frozen closed-loop policy rollouts. The rollout function never resets after the checked start. It consumes two observations, returns a 16-step prediction and executes indices 1:9 before replanning, updating observation history every physical step.
- At recorded frames 0, 40 and 80, compare stored inputs, live RGB with stored low-dimensional inputs, and fully live matched inputs. Both live history frames are reconstructed and checked; frame zero repeats itself. The paired conditions use identical Torch noise seeds and fixed integration grids. Saved HDF5 images are not flipped; raw live OpenGL frames are flipped once.
- Offline comparison uses both 100 and 20 sampler steps. Closed-loop results always use 100 and FP32; the offline ablation must not be confused with a live 20-step result. One draw per frame is a compact diagnostic, not an estimate of full sampling uncertainty.
- Physical metrics include position error, SO(3) angular error and gripper sign/magnitude error, per horizon and for the executed interval. Finger joints, grasp contact, height, target tracking, reference EEF differences and action histories accompany videos.

All 864 expected offline action rows, all successful controls and all three completed matched policy starts are required for `completed_diagnostic`. Policy failure can be a valid completed diagnostic; failed setup, missing offline records or unmatched starts cannot be presented as a completed experiment. These are fit-start checks, not final held-out success rates. Fully observed trajectory drift after divergence is descriptive, not the error against the same physical state.

## Runtime and persistence

An isolated Python 3.12.3 environment under /tmp uses the notebook-11 simulator pins and [the official PyTorch 2.6.0 / torchvision 0.21.0 CUDA-12.4 pair](https://pytorch.org/get-started/previous-versions/). This differs from the baseline's recorded Python 3.13 / Torch 2.11 GPU runtime; strict state loading, import checks and cloud execution must establish functional compatibility. No bitwise cross-runtime reproducibility is claimed. Setup downloads several GB; 100-step full-model inference can take substantial time. These costs are diagnostic, not training.

The report includes available runtime/upstream source, dependency versions, source and checkpoint hashes, partial errors, original/replay/policy movies, PNG/SVG figures, CSV/JSONL telemetry and raw predictions/inputs in NPY/NPZ. Weights, Dataset copies, temporary environments and caches are excluded. Setup/process errors are caught so the archive cell runs before optional preview. A terminated Kaggle host cannot be made persistent by notebook exception handling; preserve the saved version.

Local tests cover image interventions, row convention, observation/action alignment, no-reset starts, closed-loop termination, physical metrics, missing-record status and archive creation after missing input. GPU inference, checkpoint deserialization and the real simulator workflow subsequently executed in run 20261223T184726744729Z: human controls 3/3, frozen policy 0/3, no policy grasp. See the [verified result](../evidence/2026-12-23-can-matched-policy/README.md). Local tests alone did not establish these cloud outcomes.

## Interpreting the outcome

Poor stored-input action predictions motivate inspecting learning and action decoding/normalization. A paired stored-versus-live-RGB degradation indicates visual-domain sensitivity; it does not uniquely prove a camera bug. Reasonable recorded-input predictions with failed live rollout motivate examining closed-loop drift, gripper timing and training coverage. Use the full telemetry and Büşra's controlled training results before choosing a remedy. This notebook makes no automatic retraining or final-policy selection decision.
