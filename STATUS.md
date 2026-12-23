# Project status

## Physical rewind component now verified

Notebook 14 passed on Kaggle: 70 logged motion steps, 30-step physical rewind, approximately 0.106 mm final position error. A separate scripted-alarm engine probe charged one 30-step rewind inside an 80-step cumulative budget. [Verified report](reports/2026-12-23-physical-rewind-complete/README.md). This is physical adapter/component validation, not learned policy, detector, calibration or recovery success. Notebook 13's appearance report is still pending review. Earlier milestone narratives below remain historical.

## Latest verified result: matched Can diagnosis

Notebook 12 completed run `20261223T184726744729Z`: human controls 3/3, the frozen step-3,500 Can policy 0/3 from matched starts, no recorded grasp in any policy episode. All 864 offline action rows and 1,200 policy telemetry steps were independently checked. Stored versus live RGB raised mean executed position error from 3.410 to 3.911 cm at 100 sampler steps; appearance sensitivity is measured, but no unique failure cause or recovery gain is established. [Full result and nine videos](reports/2026-12-23-can-matched-policy/README.md).

The full-proposal engineering/research-work estimate is approximately **45% (roughly 40–50%)**, not a model success rate. [Proposal commitment audit](docs/PROPOSAL_PROGRESS_AUDIT.md) separates implementation from real execution and lists the remaining scoring, calibration, live recovery, paired benchmark and final deliverables. Next: controlled current-versus-recorded appearance comparison; Büşra separately owns Can training. The sections below retain earlier milestone statements and should be read in that chronology.

## Latest verified progress

Notebook 08 completed all six GPU/modern-simulator phases in run `20261218T205342700319Z`. Can completed 2,500 additional updates, reaching step 3,500; the fixed validation panel selected that step's EMA. Exact serialized continuation passed. Source/data/config/normalizer identities, 3,500 canonical update/window rows, 48 generated prediction chunks and all six episode logs were verified. The [complete report](reports/2026-12-18-can-extension-complete/README.md) preserves 243 original files, 64 PNGs, 12 SVGs and six videos.

On the same expanded recorded validation panel, position error improved from 4.78 cm to 3.22 cm and rotation error from 11.28 to 7.95 degrees. Live task success remained **0/3 before and 0/3 after** on matched seeds, each episode completing 400 steps. This is measured offline improvement without demonstrated manipulation or recovery success. Actual new best/last checkpoint bytes remain in the full saved Kaggle output, outside the supplied ZIP and Git.

All 69 local implementation tests previously passed, and the integrated GPU workflow has now executed externally. No code changed during this evidence import. The next gate is diagnosis of live grasp/control/scene behavior before another long training run or score/calibration work.

Fast Can training (December 23): [notebook 10](notebooks/10_train_can_fast.ipynb) is **the next run**. It first replays recorded demonstrations to test the simulator, then trains Can from step 3,500 at the official batch size while testing it live, and keeps the weights that succeed most. The policy has seen its data only about 1.6 times so far; the official recipe is 800. All 94 local tests pass and the scripts ran end to end on CPU; nothing has run on a GPU. See [decision 0005](docs/decisions/0005-fast-can-training.md).

Score models (December 21): logpZO and RND are implemented from the pinned FAIL-Detect source, with a `Models` adapter for the recovery engine and [notebook 09](notebooks/09_fit_score_models.ipynb) to fit them on the frozen policies. All 77 local tests pass; GPU fitting has not run. Scores are tied to one policy checkpoint: do not fit a task until its policy is final. Neither is final yet: every policy so far, including the step-3,500 Can policy, failed all its recorded closed-loop episodes. See [score models](docs/SCORE_MODELS.md).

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

Keep the full saved notebook-08 output containing Can best.pt and last.pt. Review the preserved live before/after trajectories for grasp/contact, target tracking and observation/scene mismatch. Validate compatibility before any matched-state demonstration-action replay. The completed extension report is already archived; neither initial training nor notebook 08 needs to be repeated merely to obtain records. Learned scoring, successful independent calibration and main recovery experiments remain pending.

## Environments and scope

The Windows core environment and Linux simulator environment are separate. The latter lives at `/home/burak/.local/share/sg-recover/venv-sim`. NVIDIA is visible in WSL, but the verified EGL renderer was Mesa llvmpipe on CPU. The full model and exact serialized continuation were subsequently verified on Kaggle Tesla T4; no local Torch/CUDA training is claimed.

```powershell
.\scripts\run.ps1 test
.\scripts\run.ps1 smoke
```

Repository-authored content now uses English. Numerical evidence and camera files are preserved. Published machine-specific paths use documented aliases; originals are retained privately. Chat language does not determine repository language.
