# Project status - December 16, 2026

## Latest verified progress

The completed Square pilot is archived in `reports/2026-12-16-square-policy-pilot`: three 400-step trials, 0/3 success, with full records and video. Source inspection and image comparison identified a concrete live-input defect: raw OpenGL rows were not reversed like robomimic's stored dataset observations. The adapter now performs one explicit row conversion, with a no-double-flip regression, and notebook 06 prepares one corrected trial per task. Actual corrected-policy performance is unmeasured. Earlier 0/3 results characterize the old misoriented interface, not necessarily the trained policy with correct inputs.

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

Dataset content download, SHA-256/schema verification and 160/40 trajectory split; legacy/modern scene compatibility; actual policy/score adapters; CUDA training setup; policy/logpZO/RND training; successful-rollout calibration; throughput pilot; paired main experiments; final analysis, report, presentation and videos.

## Next concrete step

Run the English [data preparation notebook](notebooks/01_prepare_dataset.ipynb) in a private Kaggle CPU notebook with Internet enabled. Save the output version, inspect the preparation manifest and create a private Dataset from the `sg-recover-dataset` directory after a passing audit. The earlier [preflight notebook](notebooks/00_kaggle_preflight.ipynb) remains available for a lightweight runtime/metadata check. See [data preparation](docs/DATA_PREPARATION.md).

No Kaggle Dataset or training job has been created by this project yet. The data-preparation code passed offline fixtures and a bounded live header probe; a full Kaggle download/audit is still pending. Neither notebook performs model training.

The local C: drive had approximately 6.17 GB free at inspection; data, CUDA dependencies, caches and checkpoints exceed that working budget. Large downloads have not been started locally.

## Environments and scope

The Windows core environment and Linux simulator environment are separate. The latter lives at `/home/burak/.local/share/sg-recover/venv-sim`. NVIDIA is visible in WSL, but the verified EGL renderer was Mesa llvmpipe on CPU. Torch/CUDA training is not yet verified.

```powershell
.\scripts\run.ps1 test
.\scripts\run.ps1 smoke
```

Repository-authored content now uses English. Numerical evidence and camera files are preserved. Published machine-specific paths use documented aliases; originals are retained privately. Chat language does not determine repository language.
