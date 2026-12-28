# SG-Recover: Score-Guided Recovery for Generative Robot Policies

SG-Recover studies whether a robot can respond to a calibrated failure alarm by physically returning only the robot to an eligible pose and selecting a fresh action chunk using frozen learned scores.

**Next:** finish the main Can comparison with notebook 20 ([Gonca's half](notebooks/20_can_main_gonca.ipynb)), which replaces notebook 17. Notebook 15 has now completed all 14 nominal episodes on two starts with no errors, alarms or rewinds. This passes nominal wiring, not recovery effectiveness. [Verified result](reports/2026-12-27-real-recovery-nominal-pilot/README.md).

**Evidence:** contributor records report 17/20 fresh Can baseline successes at step 10,300, fitted scores and successful alarm calibration; full source outputs still require import. Independently archived evidence verifies demonstration replay and a physical robot-only rewind component. These do not establish a learned recovery advantage. The original Square commitment and the main paired comparison remain unresolved.

Use the [finishing plan](docs/FINISHING_PLAN.md), [current status](STATUS.md) and [final report draft](docs/FINAL_REPORT_DRAFT.md). Completed diagnostic notebooks do not need to be rerun. No new training is currently scheduled. [Earlier README snapshot](README_HISTORY.md).

Repository: [itu-itis23-kaplang22/SG-Recover_ROBOTIC](https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC). Python package: `sg-recover`. Repository documentation, authored reports, notebook text and command messages use English.

## Latest Square baseline result

The independently audited notebook-18 intermediate output confirms Square 10/10 versus parent 0/10 on the same ten fresh starts, selected step 13888. This is baseline learning, not Square recovery success. [Evidence](reports/2026-12-27-square-baseline-confirmation/README.md). Score fitting and alarm calibration have since completed: 200 successes in 256 attempts. [Report](reports/2026-12-28-square-scores-calibration/README.md). [Repair missing report videos without retraining](docs/SQUARE_REPORT_EXPORT.md).

## Additional experimental work

The owner reopened the original Square task. [Notebook 18](notebooks/18_square_training_pipeline.ipynb) independently prepares Square continuation, fresh before/after confirmation, and gated Square-only score/calibration stages. [Notebook 19](notebooks/19_can_parameter_ablations.ipynb) prepares K/lambda/minimum-age/abort ablations or an optional fresh-seed larger Can grid. Both preserve all generated evidence; neither is claimed executed or complete. [Square guide](docs/SQUARE_PIPELINE.md), [remaining Can experiments](docs/EXTENDED_EXPERIMENTS.md).

## Project guide

After the real notebook-15 pilot is audited, [notebook 17](notebooks/17_can_comparison_ablation.ipynb) runs the exploratory Can comparison and component ablations in one workflow, retaining all videos, telemetry, tables and figures. [Settings, resume and interpretation](docs/COMPARISON_ABLATION.md). It is prepared, not a completed benchmark.

| Document | Purpose |
|---|---|
| [Experiment summary](docs/EXPERIMENT_SUMMARY.md) | Every experiment: what was done, the result and what it means |
| [Submission checklist](docs/SUBMISSION_CHECKLIST.md) | Required formats, controlled ablations and evidence checks |
| [Finishing plan](docs/FINISHING_PLAN.md) | Current execution gates and submission criteria |
| [Final report draft](docs/FINAL_REPORT_DRAFT.md) | Evidence-backed manuscript and visibly pending experimental results |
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

- **Latest local suite: 182 tests run, 156 passed and 26 skipped.** These are implementation checks, not GPU task outcomes. The [validation record](reports/square-export-local-validation/summary.json) also records the handled-setup-failure archive check. The original 19 core checks passed in Linux/Python 3.12.
- **175 synthetic episode checks** cover seven methods, five conditions and five seeds. These use a software fixture, not robot physics or trained models.
- **Can and Square physics/camera checks** each completed 100 control steps with two 84x84 cameras and a maximum pose-hold error below 1 cm after correcting the orientation frame. The renderer was Mesa llvmpipe through EGL.
- Failed setup attempts, a native OSMesa crash and the earlier body-frame control error are preserved in the [simulator validation report](reports/2026-12-15-simulator-validation/README.md).

Actual GPU initial training, the exact serialized continuation gate and the Can step-3,500 extension also completed. The old step-3,500 matched live pilot was unsuccessful; later selected-model success is contributor-reported above. No recovery advantage is established.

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

The engine receives the fitted RND/logpZO networks through the `Models` interface (`FrozenScoreModels`); synthetic scores in the tests only exercise that contract.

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
