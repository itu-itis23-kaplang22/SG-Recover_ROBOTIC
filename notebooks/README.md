## Corrected disturbances: notebook 20

[20_can_corrected_disturbances.ipynb](20_can_corrected_disturbances.ipynb) repeats the seven-method comparison with a working object displacement and gripper opening. In notebooks 17 and 19 these two conditions did not act as intended ([decision 0009](../docs/decisions/0009-corrected-disturbances.md)). Same four inputs, GPU T4 x2 and Internet. The default is 70 episodes. `MODE='main'` runs up to 1,750 in at most five hours and also works on Colab; `MODE='ablations'` replaces notebook 19 (300 episodes). It has not run yet.

## Main Can comparison: notebook 20, Gonca's half

[20_can_main_gonca.ipynb](20_can_main_gonca.ipynb): seven methods, five conditions, starts 56025-56049, at most five hours. Same four inputs as notebook 15, GPU T4 x2 and Internet, Save & Run All. Büşra runs starts 56000-56024 with her notebook 20. It replaces notebook 17. Notebook 18 has completed, including scores and calibration.

## Square training completed; scores/calibration still in progress

The notebook-18 intermediate report verifies step-13888 Square weights at 10/10 fresh confirmation versus parent 0/10. [Evidence](../reports/2026-12-27-square-baseline-confirmation/README.md). Keep the currently running score fit; do not reimport/restart to fix ZIP packaging. The original archive filter omitted per-seed MP4s; future exports are fixed, and the existing run can use the [single final export cell](../docs/SQUARE_REPORT_EXPORT.md) after all stages finish. Actual weights and videos require the full saved output, not the old small ZIP.

## Independent experimental work: Square 18 and remaining Can experiments 19

- [18_square_training_pipeline.ipynb](18_square_training_pipeline.ipynb): prepared Dataset + full SG-04 Square output, GPU/Internet. Replay gate, two-hour continuation, ten fresh paired confirmation starts, then Square-only score fitting and 200-success calibration if the declared promotion gate passes. [Guide](../docs/SQUARE_PIPELINE.md). No Can band reuse; no Square recovery-benchmark claim.
- [19_can_parameter_ablations.ipynb](19_can_parameter_ablations.ipynb): same four Can inputs as 17, fresh seeds, 180 planned K/lambda/age/abort episodes by default. Optional separate MODE=main selects the fresh-seed 1,750-episode Can fallback grid; actual quota/time must support it. [Guide](../docs/EXTENDED_EXPERIMENTS.md). No duplicate 17 starts.

Run 18 alongside 17 only if Kaggle grants the GPU session; queue 19 when a slot is free. All notebooks save handled failures and keep actual completion counts. New GPU execution remains pending.

## Latest result and next run

Notebook 15 now completed 14/14 nominal episodes on two starts with no errors, alarms or rewinds. [Verified result](../reports/2026-12-27-real-recovery-nominal-pilot/README.md). Next use [17_can_comparison_ablation.ipynb](17_can_comparison_ablation.ipynb), same four inputs, GPU T4 x2 and Internet, for the exploratory disturbed comparison. Real recovery/ablation effects remain unmeasured. Preparation-time pending statements below retain their own chronology.

## After notebook 15: one comparison and ablation notebook

[17_can_comparison_ablation.ipynb](17_can_comparison_ablation.ipynb): the same four inputs, GPU T4 x2 and Internet. Seven methods, five conditions, five paired starts (175 planned exploratory Can episodes); up to two GPU workers, four-hour soft evaluation limit, per-episode video/CSV/JSONL/events, paired component contrasts, PNG/SVG figures, visible errors/missing pairs, verified continuation and intermediate ZIP snapshots. Run only after auditing notebook 15. Download sg-recover-comparison-ablation-report.zip. [Guide and limits](../docs/COMPARISON_ABLATION.md). No new training or report-writing task is introduced. Real GPU execution is pending.

# Current Kaggle execution priority

**Run notebook 15 next** after its four input roles are READY. [Input list and finishing sequence](../docs/FINISHING_PLAN.md). Do not rerun training or old diagnostics to complete this gate. The original supplied notebook-15 attempt executed zero episodes because input discovery failed.

Notebook 16 is optional CPU-only mechanics work while inputs are unavailable; no Dataset/model input is required for it. It is not a prerequisite to opening notebook 15. Gonca owns the remaining work.

The notebook catalogue and milestone instructions below are retained for reproduction. Older parallel assignments, next-step headings and pending statements describe their own historical stage.

## While model access is pending: CPU disturbance mechanics

Use [16_disturbance_components.ipynb](16_disturbance_components.ipynb), Accelerator NONE, Internet on and no inputs. It checks all five scenario components with scripted motion, including one-time faults during physical return, and saves sg-recover-disturbance-probe-report.zip. [Guide and provisional settings](../docs/DISTURBANCE_COMPONENTS.md). No trained policy/score/band is required. Real component execution remains pending until the report is inspected.

## Run two independent follow-ups in parallel

## Next: real recovery integration pilot

[15_can_recovery_integration_pilot.ipynb](15_can_recovery_integration_pilot.ipynb): GPU, Internet, prepared Dataset + full selected SG-10 policy output + SG-09 score output + completed real alarm calibration output (band.npz/summary.json). It runs 14 nominal episodes, all seven methods from two fresh paired starts, without retraining. Download sg-recover-real-recovery-pilot-report.zip. [Guide](../docs/REAL_RECOVERY_PILOT.md). This pilot is prepared, not yet executed.

[Notebook 13](13_can_appearance_comparison.ipynb): GPU T4 x2, prepared Dataset and full SG-08 output; compare current/recorded appearance with the same frozen policy. [Notebook 14](14_physical_rewind_probe.ipynb): CPU/None, Internet, no inputs; check physical robot-only rewind and scripted engine accounting. Both save ZIPs before previews and never train models. [Instructions and limits](../docs/PARALLEL_NOTEBOOKS.md). Notebook 14 passed its physical component check; [verified result](../reports/2026-12-23-physical-rewind-complete/README.md). Notebook 13 awaits report inspection. This is not learned recovery success.

# Kaggle notebooks

## Gonca: compare the frozen model after successful human replay

Use [12_can_matched_policy_comparison.ipynb](12_can_matched_policy_comparison.ipynb), GPU and Internet on, with the prepared Demonstrations Dataset and the full notebook-08 output including step-3,500 Can best.pt/checkpoints.json. It repeats the three successful human controls, compares stored/live-image predictions and runs the frozen policy from the same checked starts. No training is launched. Download sg-recover-can-matched-policy-report.zip. [Guide and limits](../docs/CAN_MATCHED_POLICY_COMPARISON.md). This cloud workflow completed: human controls 3/3, frozen learned policy 0/3 with no grasp. [Verified report](../reports/2026-12-23-can-matched-policy/README.md).

## Gonca: run the CPU interface diagnostic

Use [11_can_replay_diagnostic.ipynb](11_can_replay_diagnostic.ipynb), Accelerator NONE and Internet on, with only SG-Recover Demonstrations attached. It replays three recorded Can demonstrations, validates multiple start fields and preserves physical telemetry, images and reference/replay videos. It never loads policy weights or starts training, and always reaches report archival after handled setup/replay failures. Download the can-replay-diagnostic report ZIP. See [the short guide](../docs/CAN_INTERFACE_DIAGNOSTIC.md). Büşra's notebook-10 training workflow remains separate.

## Executed result: run of December 18, 2026 UTC

Notebook 08 completed all phases: Can reached global update 3,500 and improved recorded-observation errors, while matched live success remained 0/3 for both policies. [Complete report and six videos](../reports/2026-12-18-can-extension-complete/README.md). The full GPU continuation is now externally verified; preparation-time pending statements below are historical. Preserve the saved output for actual new weights; do not repeat training merely to recover this report.

## Continue Can and compare in one run

Use [08_can_continue_compare.ipynb](08_can_continue_compare.ipynb): GPU T4 x2, Internet, the prepared Dataset and original completed SG-04 output including actual `can/last.pt`. It restores full training state, verifies serialized continuation, runs up to 2,500 additional Can updates and compares original/selected policies on recorded windows and three matched live seeds each. Every trial has video. Keep the full saved output for last/best weights; download the small report ZIP for review. See [the complete guide](../docs/CAN_CONTINUATION_NOTEBOOK.md). This workflow has now executed; see the archived result above.

## Next executable step: recorded-observation diagnosis

The full saved camera-alignment report has been imported. Use [07_recorded_policy_diagnostic.ipynb](../notebooks/07_recorded_policy_diagnostic.ipynb) with the prepared Dataset and completed SG-04 training output. It performs 24 frozen predictions and exports physical metrics, references and plots; no retraining or simulator episode is started. Follow [the execution guide](../docs/RECORDED_POLICY_DIAGNOSTIC.md). Local tests pass; this new GPU notebook is not yet executed.

## Current result: December 17

The corrected camera-alignment notebook completed one unsuccessful 400-step trial per task, with no cell errors. Its [executed evidence](../reports/2026-12-17-camera-alignment-pilot/README.md) is archived. The row-convention fix alone was insufficient. Follow the [baseline diagnosis plan](../docs/BASELINE_DIAGNOSIS.md) before further GPU work. Earlier preparation and pending-run descriptions below are retained as historical workflow context.

## Check corrected camera orientation next

The Square follow-up completed 0/3, and source/video inspection identified a vertical-row convention defect in the live interface. Use [06_camera_alignment_pilot.ipynb](06_camera_alignment_pilot.ipynb) for one matched seed per task with corrected RGB rows and unchanged model weights. Attach the same Dataset and completed SG-04 training output; select GPU/Internet and Save & Run All once. It produces `sg-recover-camera-alignment-report.zip` before previews. No retraining is performed. The corrected GPU effect is not yet measured; see [the diagnosis](../reports/2026-12-16-square-policy-pilot/README.md).

## Execute saved policies in simulation

The first saved pilot completed Can 0/3, then stopped in report/display code before Square. Its [confirmed log record](../reports/2026-12-16-policy-pilot-confirmed-log/README.md) is preserved. The corrected template archives before preview and guards MP4 display. Use [05_square_only_pilot.ipynb](05_square_only_pilot.ipynb) for the three remaining Square trials; it does not repeat Can or retrain the models. Attach the same Dataset and completed training output, and start only one saved GPU run. This corrected follow-up remains unexecuted.

After the initial Can/Square training stages complete, use [05_policy_rollout_pilot.ipynb](05_policy_rollout_pilot.ipynb) with GPU/Internet enabled. Attach both the prepared Dataset and the saved training notebook output containing the actual best.pt files. It verifies identities, performs a combined-runtime pose-hold gate, runs three frozen-policy episodes per task, records per-step outcomes and exports metrics, images and two videos in one small report ZIP. No local weight download or retraining is required. The GPU rollout workflow has not yet executed; see [pilot details and limits](../docs/POLICY_ROLLOUT_PILOT.md).

## Fit the logpZO and RND scores

Use [09_fit_score_models.ipynb](09_fit_score_models.ipynb) with GPU T4 x2 and Internet enabled. Attach the prepared Dataset and the saved output of notebook 10 (Kaggle SG-10, version 3). The notebook fits Can only and picks the final policy by its SHA-256 (`FROZEN_POLICIES`), so other attached weights are ignored. It verifies identities, encodes fit and validation windows with the frozen policy, fits both scores on fit windows only, and exports losses, score summaries and sanity AUROCs in a small ZIP. Score weights stay in the saved output. The Can run took 2 h 10 min on December 24 (Kaggle SG-09, version 1); see [the results](../docs/SCORE_MODELS.md#can-results-december-24).

## Check the action score and calibrate the alarm

Use [13_calibrate_can_alarm.ipynb](13_calibrate_can_alarm.ipynb) with GPU T4 x2 and Internet enabled. Attach the prepared Dataset, the saved output of SG-10 (version 3) and the saved output of SG-09 (version 1). It tests whether RND prefers good actions for the same observation, runs the unmodified Can policy until 200 runs succeed, and fits the alarm band. The rules are in [decision 0006](../docs/decisions/0006-can-only-and-alarm-calibration.md). It ran on December 24 in 46 minutes ([results](../docs/SCORE_MODELS.md#rnd-ranking-and-alarm-calibration-december-24)). Numbers 11 and 12 are Gonca's notebooks.

## Start here

Import [00_kaggle_preflight.ipynb](00_kaggle_preflight.ipynb) into a new private Kaggle notebook. Start with GPU disabled and Internet enabled, then run all cells.

The notebook is standalone: no GitHub credentials, data attachment, package installation or local dataset upload is needed. It records the runtime, package versions, storage and bounded official archive metadata. CUDA being unavailable is expected with GPU disabled.

Save the notebook/output version. The printed output directory contains `runtime.json`, `archive-index.json` and `README.md`. Missing packages and errors determine the next setup step.

This is not a training notebook. No demonstrations, simulator checks or learned-policy runs are performed. Actual training requires verified adapters, dataset preparation, a pinned environment and a short GPU/resume pilot.

See [the full Kaggle plan](../docs/KAGGLE_PLAN.md) and [training readiness](../docs/TRAINING_READINESS.md).

## Prepare the actual data

Import [01_prepare_dataset.ipynb](01_prepare_dataset.ipynb) into a private CPU notebook with Internet enabled. Use Save Version > Save & Run All, then create a private Dataset from the saved `sg-recover-dataset` output directory. It downloads only the two required PH absolute-action files, validates integrity/schema, and writes trajectory split lists. See [data preparation](../docs/DATA_PREPARATION.md).

The second notebook is self-contained and can run without an attached input Dataset. It performs no model training or GPU work. The user completed preparation and supplied the subsequent environment-check archive; its integrity and split-check outputs have been inspected.

## Check the mounted Dataset and simulator

Import [02_environment_check.ipynb](02_environment_check.ipynb) into a private CPU notebook with Internet enabled and attach exactly one version of the prepared demonstration Dataset. Use Save Version > Save & Run All. The notebook verifies both complete SHA-256 digests and disjoint 160/40 trajectory splits, installs an isolated simulator environment, and runs 100 pose-hold steps per task with both cameras.

Retain the saved `sg-recover-environment` output directory, including installation logs, resolved packages, camera images and `summary.json`. The supplied cloud run passed and is retained in [the environment report](../reports/2026-12-16-kaggle-environment-check/README.md). A passing check validates this modern simulator setup only. Legacy compatibility and a short GPU training/resume pilot remain prerequisites for full training.

## Verify the model input pipeline

Import [03_training_input_check.ipynb](03_training_input_check.ipynb), attach the same prepared Dataset, and use a private CPU notebook with Internet enabled. Run all cells to check action roundtrips, streaming image windows and fit-only normalization for both tasks. The last cell creates a downloadable small report ZIP. Save the executed notebook version. This cloud audit is pending execution; see [training inputs](../docs/TRAINING_INPUTS.md) for details and limits.

The owner has now supplied the successful cloud output: [verified input audit](../reports/2026-12-16-kaggle-training-inputs/README.md). Original evidence is preserved.

## Train and report in one notebook

Use [04_train_image_policy.ipynb](04_train_image_policy.ipynb) with GPU and Internet enabled, attach the same prepared Dataset, and save/run the complete version. It includes the input audit, full upstream image policy, actual checkpoint-resume pilot, initial training for both tasks, CSV/JSON metrics, visualizations, reports and a small report ZIP. Notebook 03 does not need to be run separately. Large checkpoints stay in saved notebook outputs. Read [training instructions and validation limits](../docs/IMAGE_POLICY_TRAINING.md) before interpreting the results. The first GPU attempt reached optimization but failed the continuation gate; the corrected device-placement workflow awaits a new run.

## Train Can faster, with live tests

Use [10_train_can_fast.ipynb](10_train_can_fast.ipynb) with GPU T4 x2 and Internet enabled. Attach the prepared Dataset and the full saved output of notebook 08, then use Save & Run All. The first run is a smoke test (`SMOKE_TEST = True`, roughly half an hour). If it passes, set `SMOKE_TEST = False` and run again: it trains for up to 8 hours, tests snapshots live, and confirms the best one on fresh starts. The long run is skipped if the simulator check fails or is inconclusive. Keep its full saved output: `artifacts/can/best.pt` is the policy for notebook 09, and `last.pt` allows more training.
