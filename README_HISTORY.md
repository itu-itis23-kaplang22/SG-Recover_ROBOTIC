# Historical README snapshot

Preserved before replacing conflicting status summaries with a single current entry point. Use [README](README.md) for current execution.

# SG-Recover: Score-Guided Recovery for Generative Robot Policies

Current integration: the reviewed training/score/calibration branch and Gonca's verified diagnostics are consolidated on `gonca/recovery-integration`. [Notebook 15](notebooks/15_can_recovery_integration_pilot.ipynb) now prepares the real selected Can policy, fitted scores, calibrated band and physical rewind in a 14-episode nominal pilot. [Instructions](docs/REAL_RECOVERY_PILOT.md). It has not yet run on Kaggle. Contributor-reported training/calibration results are distinguished from independently imported report archives. Full proposal scope is not silently reduced by this Can pilot.

Earlier status snapshots are retained below as historical evidence.

SG-Recover studies how a robot can respond to a failure alarm by returning to an eligible robot pose and selecting a fresh action chunk using scores learned from successful demonstrations.

**Status:** verified demonstrations, the full image policy, resumable GPU training and modern-simulator pilots are implemented. The latest Can extension reached step 3,500 and improved recorded-observation precision, but both original and extended policies achieved 0/3 in matched live trials. Further training with live tests (notebook 10, December 24) then raised Can to **17 of 20 fresh live starts**, compared with 5 of 20 for the step-3,500 weights on the same starts. Square, learned recovery scores, calibration and the main recovery benchmark remain unresolved. See [current status](STATUS.md) and the [complete Can result](reports/2026-12-18-can-extension-complete/README.md).
**Status:** notebook 12 completed a matched Can diagnosis: human commands succeeded 3/3, the frozen learned policy 0/3, with no grasp recorded. Image interventions measured a visual-domain effect; the sole cause is unresolved. Score fitting, successful-rollout calibration, live recovery and the main paired benchmark remain outstanding. See the [latest verified result](reports/2026-12-23-can-matched-policy/README.md), [proposal completion audit](docs/PROPOSAL_PROGRESS_AUDIT.md) and [current status](STATUS.md).

| Latest Can comparison | Original | Extended |
| --- | --- | --- |
| Global optimizer updates | 1,000 | 3,500 |
| Position error on the same recorded validation windows | 4.78 cm | 3.22 cm |
| Rotation error on the same recorded validation windows | 11.28 degrees | 7.95 degrees |
| Matched live task success | 0/3 | 0/3 |

These offline errors are not task-success rates. All six episode videos, raw predictions, update logs, source identities and English reports are versioned; actual large checkpoints remain in saved Kaggle outputs.

Repository: [itu-itis23-kaplang22/SG-Recover_ROBOTIC](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC). Python package: `sg-recover`. Repository documentation, authored reports, notebook text and command messages use English.

## Project guide

| Document | Purpose |
|---|---|
| [Project plan](PROJECT_PLAN.md) | Milestones, acceptance criteria and remaining work |
| [Current status](STATUS.md) | Completed work and the next concrete step |
| [Architecture](docs/ARCHITECTURE.md) | Recovery logic, clocks, interfaces and action conventions |
| [Training readiness](docs/TRAINING_READINESS.md) | Dataset sizes, hardware and outstanding training requirements |
| [Kaggle plan](docs/KAGGLE_PLAN.md) | Proposed cloud storage, preflight and resumable training workflow |
| [Kaggle notebook guide](notebooks/README.md) | The first notebook to import and run |
| [Data preparation](docs/DATA_PREPARATION.md) | Stream the required Can/Square data and create a private Kaggle Dataset |
| [Simulator setup](docs/SIMULATOR_SETUP.md) | Reproduce the modern physics/camera smoke check |
| [Score models](docs/SCORE_MODELS.md) | logpZO/RND definitions, fitting protocol, diagnostics and engine adapter |
| [Fast Can training](docs/decisions/0005-fast-can-training.md) | Simulator check, larger batches and selection by live success (notebook 10) |
| [Upstream audit](docs/UPSTREAM_AUDIT.md) | Pinned FAIL-Detect source and compatibility findings |
| [Work log](docs/WORK_LOG.md) | Development history, failures and decisions |
| [Reports](reports/README.md) | Persistent validation evidence |
| [Contribution guide](CONTRIBUTING.md) | Recording, validation and repository conventions |
| [Git and storage](docs/GIT_AND_STORAGE.md) | What is versioned and where large artifacts live |

## Verified so far

- **69 local tests pass**, covering recovery/statistics, data integrity, action conventions, reports, continuation clocks, exact comparison pairing and real subprocess success/failure preservation with explicit replacement child fixtures. These fixtures are not GPU or robot results. The original 19 core checks also passed in Linux/Python 3.12.
- **175 synthetic episode checks** cover seven methods, five conditions and five seeds. These use a software fixture, not robot physics or trained models.
- **Can and Square physics/camera checks** each completed 100 control steps with two 84x84 cameras and a maximum pose-hold error below 1 cm after correcting the orientation frame. The renderer was Mesa llvmpipe through EGL.
- Failed setup attempts, a native OSMesa crash and the earlier body-frame control error are preserved in the [simulator validation report](reports/2026-12-15-simulator-validation/README.md).

Actual GPU initial training, the exact serialized continuation gate and the Can step-3,500 extension also completed. The matched live pilot remains unsuccessful; no recovery advantage is established.

## Repository layout

| Path | Contents |
|---|---|
| `src/sg_recover/` | Calibration, ranking, rewind, episode engine, statistics and CLI |
| `tests/` | Behavioral and bounded-transfer checks |
| `configs/protocol.json` | Draft experiment protocol and disjoint seed ranges |
| `scripts/` | Setup, validation, packaging and archive-inspection utilities |
| `notebooks/` | English Kaggle data, setup, training, diagnosis and integrated continuation workflows |
| `src/sg_recover/data.py` | Bounded selective ZIP extraction, HDF5 audits and trajectory splits |
| `environments/` | Requested and resolved simulator dependencies |
| `docs/` | Architecture, decisions and research records |
| `reports/` | Small, versioned milestone evidence |
| `source/` | Original English proposal, LaTeX source and upstream metadata |
| `vendor/`, `data/`, `checkpoints/`, `runs/` | Local artifacts excluded from Git |

## Run the core locally

With Python 3.10 or newer:

```bash
python -m venv .venv
python -m pip install -e ".[data,training-data,reporting]"
python -m unittest discover -s tests -v
```

Activate the virtual environment before installing/running, or invoke its Python executable explicitly. On Windows:

```powershell
.\scripts\setup-local.ps1 -Python <python-executable-path>
.\scripts\run.ps1 test
.\scripts\run.ps1 doctor
.\scripts\run.ps1 smoke
```

`smoke` writes a new `runs/synthetic-TIMESTAMP` directory containing `episodes.jsonl`, `manifest.json`, `summary.json` and `report.md`. It refuses to overwrite an existing run. Its outputs are explicitly marked `benchmark_results=false`.

The development core environment used an existing PsychoPy Python with `--system-site-packages`; this is not a portable dependency lock. The separate modern Linux simulator environment has its own recorded package versions. The pinned full image policy has executed on Kaggle Tesla T4. The adapted training/runtime and modern simulator are not an exact legacy-scene reproduction.

## Methods

| Method | Behavior |
|---|---|
| `policy` | Continue the policy without intervention |
| `detect_stop` | Stop on the first alarm |
| `blind_retry` | Shared checkpoint/rewind procedure with one candidate |
| `random_k` | Score K candidates and select uniformly at random |
| `sg_recover` | Select the candidate with the lowest frozen selection score |
| `failure_aware` | Also penalize similarity to corresponding failed chunks |
| `early_abort` | Stop when both initial post-rewind checks remain anomalous |

Actual RND/logpZO networks are not connected yet. The engine receives them through the `Models` interface; synthetic scores only exercise that contract.

## Experimental invariants

- Rewind robot commands, never restore a previous full simulator state or object pose.
- Charge normal execution and rewind motion to the same cumulative 400-step budget.
- Preserve the current gripper command during rewind.
- Schedule external perturbations by cumulative time so a rewind cannot retrigger a one-time event.
- Use a separate RNG for random candidate selection and clear stale history after rewind.
- Use the policy-aligned `[1:9]` slice of a 16-step prediction with two observation steps.
- Fit and calibrate on successful data only, with held-out evaluation seeds.
- Validate action scaling and policy/score adapters before starting the benchmark.
- Measure threshold behavior again after intervention changes the rollout distribution.

GitHub Actions is configured for the core checks on Python 3.10/3.12; no remote CI result has been inspected yet.

## Reference

Pinned [FAIL-Detect source](https://github.com/CXU-TRI/FAIL-Detect): `b758e55f7c0c988188f2e4876ffc03ae8a3c30ed`. Third-party code retains its upstream license. This new core is not presented as a verified exact reproduction of the upstream training or calibration implementation.

## README sections replaced on December 28, 2026

**Next:** run [notebook 17](notebooks/17_can_comparison_ablation.ipynb) with the same four real inputs for the exploratory disturbed Can comparison and component ablations. [Instructions](docs/COMPARISON_ABLATION.md). Notebook 15 has now completed all 14 nominal episodes on two starts with no errors, alarms or rewinds. This passes nominal wiring, not recovery effectiveness. [Verified result](reports/2026-12-27-real-recovery-nominal-pilot/README.md).

**Evidence:** contributor records report 17/20 fresh Can baseline successes at step 10,300, fitted scores and successful alarm calibration; full source outputs still require import. Independently archived evidence verifies demonstration replay and a physical robot-only rewind component. These do not establish a learned recovery advantage. The original Square commitment and the main paired comparison remain unresolved.

Use the [finishing plan](docs/FINISHING_PLAN.md), [current status](STATUS.md) and [final report draft](docs/FINAL_REPORT_DRAFT.md). Completed diagnostic notebooks do not need to be rerun. No new training is currently scheduled. [Earlier README snapshot](README_HISTORY.md).

### Latest Square baseline result

The independently audited notebook-18 intermediate output confirms Square 10/10 versus parent 0/10 on the same ten fresh starts, selected step 13888. This is baseline learning, not Square recovery success. [Evidence](reports/2026-12-27-square-baseline-confirmation/README.md). Score fitting is in progress; later-stage results remain pending. [Repair missing report videos without retraining](docs/SQUARE_REPORT_EXPORT.md).

### Additional experimental work

The owner reopened the original Square task. [Notebook 18](notebooks/18_square_training_pipeline.ipynb) independently prepares Square continuation, fresh before/after confirmation, and gated Square-only score/calibration stages. [Notebook 19](notebooks/19_can_parameter_ablations.ipynb) prepares K/lambda/minimum-age/abort ablations or an optional fresh-seed larger Can grid. Both preserve all generated evidence; neither is claimed executed or complete. [Square guide](docs/SQUARE_PIPELINE.md), [remaining Can experiments](docs/EXTENDED_EXPERIMENTS.md).

### Project guide

After the real notebook-15 pilot is audited, [notebook 17](notebooks/17_can_comparison_ablation.ipynb) runs the exploratory Can comparison and component ablations in one workflow, retaining all videos, telemetry, tables and figures. [Settings, resume and interpretation](docs/COMPARISON_ABLATION.md). It is prepared, not a completed benchmark.
