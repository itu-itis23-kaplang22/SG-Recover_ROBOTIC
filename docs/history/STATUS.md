> **December 28:** the Can comparison with corrected disturbances is complete: 40 paired starts, 1,965 episodes in all runs, no errors. [Final results](../../experiments/5_comparison/results/README.md). Older statements below keep their own date.

> **December 27 (Büşra):** the object displacement and gripper opening used by notebooks 17 and 19 did not act as intended. Do not draw conclusions from those two conditions. [Notebook 20](../../experiments/5_comparison/notebooks/20_can_corrected_disturbances.ipynb) has corrected versions and has not run yet ([decision 0009](../decisions/0009-corrected-disturbances.md)).

## Current state, December 28

- **All experiments and results in one place:** [experiment summary](../../experiments/README.md).
- **Square pipeline (notebook 18) completed:** policy 10/10 fresh confirmation, scores fitted, alarm band fitted from 200 successes in 256 attempts (78.1%). [Verified report](../../experiments/6_square/evidence/2026-12-28-square-scores-calibration/README.md). No Square recovery comparison has been run.
- **Main Can comparison:** use notebook 20 `main`, split over two accounts. Gonca runs [20_can_main_gonca.ipynb](../../experiments/5_comparison/notebooks/20_can_main_gonca.ipynb), starts 56025-56049; Büşra runs starts 56000-56024 (`FIRST_START=0`, `SEEDS_PER_CONDITION=25`). No result yet.
- **Notebook 17 is not needed:** notebook 20 covers its methods and conditions with more starts and a grasp-triggered gripper fault. Five starts cannot reach p < 0.05 in an exact McNemar test.
- **Before merging `fix-disturbances`:** `corrected_disturbances.py` passes `ProbeDisturbances` arguments by position. Commit 9c57ced inserted `object_onset`, so the merged code raises `ValueError`. Use keyword arguments. Running notebook-20 sessions embed their own source and are not affected.

Sections below keep their earlier wording.

## Latest verified Square result

Notebook 18 policy training completed: selected step 13888, fresh paired confirmation 10/10 versus starting weights 0/10, five recorded replays successful. [Audited intermediate report](../../experiments/6_square/evidence/2026-12-27-square-baseline-confirmation/README.md). Square score training has started in the owner's subsequent log; completed Square scores, band and recovery comparison are not yet verified. The intermediate ZIP omitted videos due to a packaging filter; [export repair](../../experiments/6_square/guides/SQUARE_REPORT_EXPORT.md) recovers available files from full outputs without retraining.

The owner now prioritizes a minimum viable, transparently limited experimental submission. Large 50/100-start grids are optional extensions rather than mandatory blockers to finishing the existing small comparisons. Missing original-proposal commitments remain disclosed; small-sample results are not relabeled full-proposal completion. [Scope](../decisions/0008-minimum-viable-experimental-submission.md).

# Current project status

The owner reports **notebook 17 running**. The next independent execution is **Square notebook 18**, with **notebook 19** prepared for the remaining Can parameter ablations or a separately budgeted larger grid. [Parallel experimental instructions](../../experiments/6_square/guides/SQUARE_PIPELINE.md). Notebook 15 completed all 14 nominal episodes successfully, with no alarms or rewinds. No further Can training or rerun of completed diagnostic notebooks is currently scheduled. Gonca owns all remaining work. [Finishing plan and acceptance gates](FINISHING_PLAN.md).

## Evidence and readiness

| Work package | Current evidence | Remaining gate |
| --- | --- | --- |
| Data and simulator interface | Can/Square input audits and simulator checks; Can demonstration replay 3/3 | Preserve data and runtime identities |
| Selected Can manipulation policy | Contributor reports 17/20 fresh successes at step 10,300 versus older model 5/20 | Obtain full SG-10 v3 output and independently import its evidence |
| Learned scores and alarm | Contributor reports fitted logpZO/RND, a small ranking effect and 200 successful calibration runs | Obtain SG-09 scores and completed real calibration output; audit raw reports |
| Physical robot-only return | Notebook 14 component passed; 30 physical rewind steps; about 0.106 mm final error | Validate behavior within learned-policy recovery, including contacts and cumulative budget |
| Real integrated recovery | Notebook 15: 14/14 nominal successes on two starts, 0 errors, 0 alarms/rewinds | Normal model/score/band wiring passed; actual alarm-driven recovery remains to be exercised under disturbances |
| Disturbances | Five components implemented; notebook 16 and six new local tests prepared | Real mechanics output and learned-runner integration; provisional settings are not main protocol |
| Main comparison | Seven methods and statistical utilities exist | Measure full recovery throughput; lock scope/settings/seeds/N; execute paired evaluation |
| Final deliverables | Evidence-backed English report draft prepared | Fill audited experiment tables, then produce slides, selected videos and release index |

Latest local suite: 182 tests run, 156 passed, 26 skipped. This is software validation, not a learned recovery success rate. [Validation record](validation/square-export-local-validation/summary.json).

## Immediate Kaggle action

Open [17_can_comparison_ablation.ipynb](../../experiments/5_comparison/notebooks/17_can_comparison_ablation.ipynb), attach the same four inputs as the completed notebook 15, select GPU T4 x2 and Internet, check the first-cell READY states and declared grid, then Save Version / Save & Run All once. The default is an exploratory 175 planned episodes with a four-hour soft evaluation limit. Keep the saved version and download `sg-recover-comparison-ablation-report.zip`. [Guide](../../experiments/5_comparison/guides/COMPARISON_ABLATION.md).

Inspect the first disturbed blocks for errors, alarms, actual rewind/candidate/memory activation and equal initial-state identities. Nominal 14/14 does not establish recovery effectiveness. [Audited notebook-15 result](../../experiments/4_rewind/evidence/2026-12-27-real-recovery-nominal-pilot/README.md).

## Completion boundary

No integrated recovery advantage has been demonstrated. The baseline model's reported success does not establish that SG-Recover improves it. A controlled negative comparison is a valid research outcome; missing measurements are not results.

The owner explicitly reopened Square and the remaining parameter experiments. The new Square baseline/score/calibration pipeline is prepared; the eventual Square recovery benchmark still depends on a successful model and separate valid artifacts. Active Can configs are not silently treated as two-task execution. [Scope update](../decisions/0007-reopen-square-and-parameter-experiments.md). The original two-task proposal is not complete. No new percentage is assigned: component readiness, executed results and remaining gates are more useful than notebook count.

See the final report draft, [proposal commitment audit](PROPOSAL_PROGRESS_AUDIT.md) and historical status snapshots. Earlier percentages, old-policy 0/3 results and separate contributor task assignments remain historical records.


## Pending corrected experiments and presentation clip

- Physical timing v2: object displacement at step 24; gripper opening at steps 48–55. Two-condition notebooks are prepared, not cloud-executed or validated physical successes.
- Original notebook-17/19 evidence remains separate. No completed notebook-17 comparison has been received locally.
- Square training pipeline is unchanged. Short-demo code is prepared; final robot video selection/export is pending.
- PR 3 must not be merged. Replacement branch: gonca/recovery-integration.
