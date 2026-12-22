# Project status - December 18, 2026

## Latest verified progress

The corrected camera-input pilot completed one 400-step episode per task: Can 0/1 and Square 0/1, with no notebook execution errors. The executed source contains the row-convention correction; it was insufficient to produce success in these trials. The unchanged notebook, five figures, two videos and displayed summary are archived in [the December 17 evidence record](reports/2026-12-17-camera-alignment-pilot/README.md). The separately saved run report is now imported with complete per-step records: [saved-run evidence](reports/2026-12-17-camera-alignment-saved-run/README.md). Can produced positive gripper commands in only 2/400 steps; this is a diagnostic clue, not a proven actuator or learning defect. Notebook [07](notebooks/07_recorded_policy_diagnostic.ipynb) prepares 24 frozen recorded-observation predictions with physical metrics and diagnostic controls. All 60 local tests pass; its GPU execution remains pending.

Notebook 07 has now executed successfully on Kaggle: 24/24 predictions, process return code zero, 194 seconds excluding setup. The original best checkpoint identities and normalizer comparison gates passed. Selected validation position errors are 0.050099 m (Can) and 0.052508 m (Square), with command-sign agreement 0.968750 and 0.671875. These are offline imitation metrics, not robot success. The model improves on a fit-mean control but retains substantial component errors. The unchanged notebook and 16 figures are archived in [the executed diagnostic record](reports/2026-12-18-recorded-policy-diagnostic-notebook/README.md). The full 71-file saved-run ZIP is now imported and independently verified in [the complete diagnostic record](reports/2026-12-18-recorded-policy-diagnostic-saved-run/README.md). It repeats the same windows/seeds and is not an enlarged sample. Square command-sign errors concentrate in two windows; Can has individual fit/validation windows above 8 cm position error. The [bounded Can extension plan](docs/CAN_BASELINE_EXTENSION_PLAN.md) is implemented in notebook 08; new GPU execution remains pending.

Notebook [08_can_continue_compare.ipynb](notebooks/08_can_continue_compare.ipynb) now implements the Can continuation and comparison workflow in one saved GPU run: original recorded measurements, full-state restore with explicit new schedule and serialized gate, up to 2,500 additional updates, matched candidate diagnostics, and three live seeds per policy with all six videos. Best/last weights remain in the full saved output; the small report excludes them. [Execution and persistence guide](docs/CAN_CONTINUATION_NOTEBOOK.md). All 69 local tests pass, including subprocess success/failure preservation; [validation record](reports/2026-12-18-can-extension-offline-validation/summary.json). Actual new GPU execution is pending.

Score models (December 21): logpZO and RND are implemented from the pinned FAIL-Detect source, with a `Models` adapter for the recovery engine and [notebook 09](notebooks/09_fit_score_models.ipynb) to fit them on the frozen policies. All 77 local tests pass; GPU fitting has not run. Scores are tied to one policy checkpoint: do not fit a task until its policy is final. Neither is final yet: both initial 1,000-step policies failed every recorded closed-loop episode (Can 0/4, Square 0/1), so either may be trained further. See [score models](docs/SCORE_MODELS.md).

### Historical milestones

The following dated narrative records earlier states. References below to pending data, GPU training or corrected-pilot execution are historical, not the current task list.

The saved Version #1 log now confirms Can 0/3 over three 400-step trials, followed by a report-plotting exception and an IPython Video preview exception. Square never started, and the original later ZIP cell never executed. These are report/display defects, not a model-training interruption. Evidence is retained in `reports/2026-12-16-policy-pilot-confirmed-log`. Corrected notebooks archive before preview, guard video display and provide a Square-only follow-up to avoid repeating completed Can trials. Actual video/per-step artifact recovery and the corrected Square GPU pilot remain pending.

The supplied partial SG-05 notebook shows both modern combined-runtime pose holds passed and two Can episodes completed without success; a third is logged only to step 120. No terminal pilot error or Square results are present. Evidence is in `reports/2026-12-16-policy-pilot-partial-notebook`. An independently reproduced 0/3 Wilson-roundoff plotting defect is fixed, with all 52 local tests passing. This does not establish the actual saved-version failure cause; final cloud logs and artifact recovery remain pending.

Notebook 05 is prepared for direct use of saved best EMA weights in a six-episode closed-loop modern-simulator pilot. It includes identity checks, a separate pose-hold gate, live two-frame input/absolute-action adaptation, incremental logs, task outcome tables and sample videos. Offline adapter/episode tests pass; actual GPU rollout execution remains pending. No task-success rate is inferred from training loss.

The latest complete report `20261216T135248928797Z` records 1,000 optimizer steps for both Can and Square, with passed exact serialized continuation tests. Both 1,000-row training CSVs and project/upstream source identities were verified. Best displayed fixed-window EMA flow MSE is 0.12138653 (Can) and 0.11509893 (Square). Evidence is in `reports/2026-12-16-kaggle-initial-training-complete`. Actual `.pt` weight bytes are outside the supplied ZIP and must be preserved/verified in saved cloud outputs. Initial-stage completion supersedes earlier interrupted-run descriptions below; robot rollout success remains unmeasured.

The owner supplied a later executed notebook: Can completed its 1,000-step initial stage; Square reached 250 steps and stopped at an atomic-checkpoint free-space guard. The unchanged notebook, 17 extracted PNG outputs and displayed summaries are retained in `reports/2026-12-16-kaggle-training-attempt-02`. Can's best displayed held-out EMA flow MSE is 0.12138653 on eight fixed windows. No robot task-success rate is available. Actual trained checkpoint files and the later full report ZIP have not been supplied. Overall scope is roughly 40% complete as an estimate; see `docs/PROJECT_OVERVIEW.md`. Earlier failed-attempt statements below are historical.

The first full-policy GPU attempt reached CUDA training on Tesla T4: the 278M-parameter model completed a retained first optimizer step, but the serialized continuation gate failed because the upstream normalizer loader recreated CPU parameters. Square training did not start. Evidence is retained in `reports/2026-12-16-kaggle-training-attempt-01`. The wrapper now remaps the complete policy/EMA after restore and checks placement; its corrected GPU continuation remains pending. This supersedes earlier statements that the full model had never executed on GPU.

The supplied real training-input audit also passed: Can has 17,470 fit / 4,337 validation windows; Square has 22,974 / 5,780. Maximum physical rotation roundtrip error is below 1.7e-7 rad. Original input-audit evidence and normalizers are preserved in `reports/2026-12-16-kaggle-training-inputs`.

A combined GPU notebook now includes input checks, the full pinned upstream image policy, a real checkpoint-resume gate, initial training for both tasks, metrics, plots and exportable reports. GPU execution and training results remain pending. Existing dated offline-validation reports describe their executed implementation versions.

The saved Kaggle environment-check archive was inspected and imported into `reports/2026-12-16-kaggle-environment-check`. Both mounted Dataset checks passed, with 160 fit / 40 validation trajectories per task; both modern simulator tasks passed 100 pose-hold steps. Original evidence and its SHA-256 inventory are preserved.

Streaming training inputs, 7D/10D action conversion, padded windows, execution alignment and fit-only normalizers are implemented. Seven new tests exercise these rules, including an end-to-end fixture audit and recorded failure. Notebook 03 packages the real-data audit for CPU execution; that cloud run is pending. Policy GPU training, legacy scene equivalence, calibration and manipulation benchmarks remain pending.

The dated sections below retain earlier milestones; this record supersedes earlier pending-cloud statements.

## Completed

- Preserved the original proposal and pinned the official FAIL-Detect source.
- Created the project roadmap, draft protocol, documentation and research records.
- Implemented the simulator-independent episode engine, seven methods, conformal band, checkpoint selection, robot-only rewind, failure-aware ranking and bounded abort logic.
- Added Wilson intervals, paired bootstrap, exact McNemar and Holm utilities.
- Passed the original 19 tests in Windows and Linux; metadata and data preparation checks bring the current total to 33.
- Ran 175 synthetic integration episodes, explicitly separated from robot benchmark results.
- Installed modern robosuite 1.5.1 / MuJoCo 3.3.7 in Ubuntu WSL and recorded the resolved dependencies.
- Completed 100 control steps per task with two cameras on Can/Square. Using grip-site orientation corrected the earlier body/site mismatch; both tasks passed the 1 cm pose-hold threshold.
- Preserved failed setup attempts, the OSMesa native crash, diagnostic runs, camera frames and evidence hashes.
- Inspected the official dataset archive using only 3,998 transferred metadata bytes. Required absolute-action files total 4.61 GB uncompressed.
- Prepared a clean English repository release with Gonca as the commit author/committer, as requested by the owner. Earlier drafts are backed up privately.

## Pending

Establish baseline manipulation capability and legacy/modern scene compatibility; diagnose frozen predictions on recorded observations; select any justified training continuation; fit logpZO/RND; integrate live robot-only recovery; collect successful independent calibration rollouts; lock throughput/paired experiments; complete final analysis, report, presentation and videos.

## Next concrete step

Import notebook 08 into a private Kaggle notebook, select GPU T4 x2 and Internet, attach the prepared Dataset and original completed SG-04 output including actual Can last.pt, then use Save Version / Save & Run All once. Preserve the full output for weights and return the small can-extension report ZIP. No extension training has started locally. Do not repeat data preparation, initial training or the completed alignment pilot to recover existing outputs. No new diagnostic or continuation run has been executed locally.

## Environments and scope

The Windows core environment and Linux simulator environment are separate. The latter lives at `/home/burak/.local/share/sg-recover/venv-sim`. NVIDIA is visible in WSL, but the verified EGL renderer was Mesa llvmpipe on CPU. The full model and exact serialized continuation were subsequently verified on Kaggle Tesla T4; no local Torch/CUDA training is claimed.

```powershell
.\scripts\run.ps1 test
.\scripts\run.ps1 smoke
```

Repository-authored content now uses English. Numerical evidence and camera files are preserved. Published machine-specific paths use documented aliases; originals are retained privately. Chat language does not determine repository language.
