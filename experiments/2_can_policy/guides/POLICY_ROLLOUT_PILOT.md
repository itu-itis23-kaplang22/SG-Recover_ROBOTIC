# Saved-policy closed-loop pilot

## Next executable step: recorded-observation diagnosis

The full saved camera-alignment report has been imported. Use [07_recorded_policy_diagnostic.ipynb](../notebooks/07_recorded_policy_diagnostic.ipynb) with the prepared Dataset and completed SG-04 training output. It performs 24 frozen predictions and exports physical metrics, references and plots; no retraining or simulator episode is started. Follow [the execution guide](RECORDED_POLICY_DIAGNOSTIC.md). Local tests pass; this new GPU notebook is not yet executed.

## Current result: December 17

The corrected camera-alignment notebook completed one unsuccessful 400-step trial per task, with no cell errors. Its [executed evidence](../evidence/2026-12-17-camera-alignment-pilot/README.md) is archived. The row-convention fix alone was insufficient. Follow the [baseline diagnosis plan](BASELINE_DIAGNOSIS.md) before further GPU work. Earlier preparation and pending-run descriptions below are retained as historical workflow context.

[Notebook 05](../notebooks/05_policy_rollout_pilot.ipynb) performs the next diagnostic step after initial training: execute the frozen best EMA policy in the modern simulator and measure actual task outcomes. It does not retrain, fit score models or enable recovery.

## Inputs and execution

Create a private GPU notebook with Internet enabled and attach exactly one prepared demonstration Dataset and the saved output version of the completed training notebook. The second input must include actual `artifacts/can/best.pt` and `artifacts/square/best.pt`, their checkpoint metadata, completed summary and `upstream-source` records. The report ZIP and the exported executed notebook do not contain model weights.

Use Save Version / Save & Run All once. Avoid launching a duplicate interactive run. Artifacts are discovered from their contents rather than an account-specific mount path; select `TRAINING_ARTIFACTS` explicitly if multiple completed outputs are attached. Both best checkpoints are read directly from the read-only input mount. Last continuation states are not needed for this inference pilot and are never copied to its output.

## Gates and model interface

The runtime inherits the host CUDA Torch/torchvision stack, protects core package versions and reuses the CMake 3 egl_probe workaround. It adds robosuite 1.5.1, MuJoCo 3.3.7, Numba 0.61.2 and video dependencies. MuJoCo 3.3.7 publishes a [Python 3.13 Linux wheel](https://pypi.org/project/mujoco/3.3.7/). The archived pilot executed this combined runtime; the corrected image adapter still needs a live check. Each run first performs a separate 20-step pose hold per task, with camera/controller/state checks, before loading the real policies.

Verify checkpoint sizes and full SHA-256 against training records, Dataset file/split identities and the original source manifest. Copy only verified source files and their original license into the small output directory. Load the best EMA tensor state, move the complete policy including rebuilt normalizers to CUDA after loading, and assert parameter/buffer placement.

The first live observation is repeated to initialize the two-frame history. Thereafter history follows every physical step, so each replan receives the latest two observations. Raw simulator RGB is explicitly OpenGL-oriented: reverse its rows once to match the stored robomimic OpenCV-oriented images, then convert uint8 HWC to float32 CHW /255. Stored HDF5 images need no row conversion. An already-OpenCV input must not be flipped again. The legacy body quaternion remains a policy observation. The modern OSC controller uses absolute world xyz/axis-angle at the grip site, with compatible gains copied from source metadata. Conversion uses the first two rotation-matrix rows and executes `[1:9]` of the full unnormalized 16-step prediction. No added clipping, scripted grasp or hidden recovery changes the baseline.

## Pilot and records

Default seeds are 21001, 21002 and 21003 for each task. Every episode has at most 400 control steps and stops on success or environment termination. Global NumPy/Python, environment RNG and Torch/CUDA random sources are explicitly seeded. The global-random-based placement behavior is recorded through these seed choices; this is not a claim of bitwise reproducibility across simulator versions.

- `verified-artifacts.json`: loaded policy and Dataset identities, training step and bytes.
- `runtime.json`, per-episode `environment.json` and `renderer.json`: actual package/GPU/GL/controller/source configuration.
- `steps.jsonl` and `steps.csv`: rewards, success, termination, absolute actions, measured end-effector position, target tracking and step timing.
- `plans.jsonl` and `plans.json`: complete predicted 16-step chunks, executed range and inference timing. JSONL is flushed incrementally so earlier plans survive an error.
- `episode.json`, `episodes.csv`, `task-summary.csv`: actual outcomes, completed versus planned coverage, errors, steps, wall time and descriptive Wilson intervals.
- Training camera references, live initial/final PNGs, PNG/SVG dashboard and one two-camera MP4 per task.
- A report ZIP including videos, logs and small evidence; compilation caches and model weights are excluded.

`completed_pilot` means all planned episodes executed. Zero successes can be a valid completed diagnostic run. Errors/incomplete episodes are not silently counted as normal task failures. The denominator and coverage must be inspected before interpreting a partial run.

## Interpretation and remaining work

The completed Square report records 0/3, but source/video comparison then identified a concrete image-row mismatch in the original deployed interface. The adapter correction is documented in [the Square diagnosis](../../6_square/evidence/2026-12-16-square-policy-pilot/README.md). Notebook 06 performs a one-seed-per-task corrected-input check with the same weights. The old and corrected interfaces must be reported separately; correct-input policy quality remains unmeasured until that run.

The later saved-version log confirms the negative-yerr plotting error and a separate Video preview TypeError, with Can 0/3 budget-complete trials and no Square execution. The ZIP cell originally came after preview and was never reached. Templates now archive before display, use guarded base64 HTML video preview, and provide a Square-only task selection. See [confirmed evidence](../evidence/2026-12-16-policy-pilot-confirmed-log/README.md). These fixes do not alter the recorded Can outcomes or model weights.

The first supplied notebook export is partial: both pose-hold gates passed, two Can episodes completed without success and a third reached step 120 in the saved stream. It has no terminal pilot traceback or Square outcome. Separately, a zero-success confidence-interval roundoff defect in report plotting was reproduced and fixed; regression tests render the 0/3 case on CPU. See [partial evidence and diagnosis limits](../evidence/2026-12-16-policy-pilot-partial-notebook/README.md). The corrected report module can run without Torch, but the actual saved-version failure still needs its final log.

Three episodes per task are a small operational check, not a reliable benchmark estimate or a recovery comparison. The policy was trained for an initial stage only. The modern physical scene/cameras have not been demonstrated equivalent to the legacy data source. Shapes, pose holds or declining flow loss cannot establish scene equivalence.

Inspect generated videos and live/source observations to distinguish interface or scene problems from policy limitations. Measure inference and simulator cost before selecting a longer training schedule or larger pilot. Adequate closed-loop baseline behavior is needed before freezing the encoder and fitting logpZO/RND, calibrating alarms on fresh successful rollouts and evaluating robot-only recovery against paired controls.
