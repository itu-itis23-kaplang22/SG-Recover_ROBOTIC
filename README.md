# SG-Recover: Score-Guided Recovery for Generative Robot Policies

SG-Recover studies how a robot can respond to a failure alarm by returning to an eligible robot pose and selecting a fresh action chunk using scores learned from successful demonstrations.

**Status:** the simulator-independent recovery core and modern Can/Square physics/camera checks are implemented. Trained policy/score integration, dataset compatibility, training, calibration and the main benchmark are still pending. The estimated overall progress is approximately **20%**, a scope estimate rather than a measured completion metric.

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
| [Upstream audit](docs/UPSTREAM_AUDIT.md) | Pinned FAIL-Detect source and compatibility findings |
| [Work log](docs/WORK_LOG.md) | Development history, failures and decisions |
| [Reports](reports/README.md) | Persistent validation evidence |
| [Contribution guide](CONTRIBUTING.md) | Recording, validation and repository conventions |
| [Git and storage](docs/GIT_AND_STORAGE.md) | What is versioned and where large artifacts live |

## Verified so far

- **33 tests pass:** 19 recovery/statistics/integration checks, four bounded metadata-transfer checks and ten data preparation/integrity/schema/restart checks. The original 19 also passed in Linux/Python 3.12.
- **175 synthetic episode checks** cover seven methods, five conditions and five seeds. These use a software fixture, not robot physics or trained models.
- **Can and Square physics/camera checks** each completed 100 control steps with two 84x84 cameras and a maximum pose-hold error below 1 cm after correcting the orientation frame. The renderer was Mesa llvmpipe through EGL.
- Failed setup attempts, a native OSMesa crash and the earlier body-frame control error are preserved in the [simulator validation report](reports/2026-12-15-simulator-validation/README.md).

These results validate software and environment setup. They do not establish learned-policy task success or an advantage for SG-Recover.

## Repository layout

| Path | Contents |
|---|---|
| `src/sg_recover/` | Calibration, ranking, rewind, episode engine, statistics and CLI |
| `tests/` | Behavioral and bounded-transfer checks |
| `configs/protocol.json` | Draft experiment protocol and disjoint seed ranges |
| `scripts/` | Setup, validation, packaging and archive-inspection utilities |
| `notebooks/` | English Kaggle preflight notebook and instructions |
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
python -m pip install -e .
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

The development core environment used an existing PsychoPy Python with `--system-site-packages`; this is not a portable dependency lock. The separate modern Linux simulator environment has its own recorded package versions. The legacy training stack has not yet been validated.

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
