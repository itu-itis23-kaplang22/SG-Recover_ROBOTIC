# Recorded-observation policy diagnostic: notebook 07

The corrected live pilot completed without manipulation success. The next executable step is [07_recorded_policy_diagnostic.ipynb](../notebooks/07_recorded_policy_diagnostic.ipynb), implementing the small inference check in [the baseline diagnosis plan](BASELINE_DIAGNOSIS.md). It does not start another training job or repeat the unsuccessful simulator pilot.

## Kaggle execution

1. Create a private notebook and import notebook 07 from File / Import Notebook / Upload.
2. Enable a GPU accelerator and Internet. A single GPU is used; a second T4 is unnecessary for this implementation.
3. Attach the prepared **SG-Recover Demonstrations** Dataset.
4. Attach the completed output of **SG-04_MODEL_TRAIN**, including `artifacts/can/best.pt`, `artifacts/square/best.pt`, checkpoint metadata, normalizers and the adjacent `upstream-source` directory. Do not substitute a report ZIP or the SG-06 output. Keep only one complete training-output version attached for automatic discovery.
5. Choose **Save Version / Save & Run All once**. Do not also start an interactive Run All. Leave the original training and alignment outputs saved.
6. After completion, check `status: completed_diagnostic`, `completed_predictions: 24` and process return code zero. Download **sg-recover-policy-diagnostic-report.zip** from the saved version's Output section and share it for analysis.

If a process fails, the notebook still proceeds to a small ZIP with the process log and available partial records. A bootstrap failure occurs earlier; retain `bootstrap.log`. No task-success conclusion is drawn from a partial report.

## What is measured

Per task, four validation trajectories and two fit trajectories contribute one phase window each, selected deterministically across the declared split. Two seeded complete 16-step predictions are retained per window: 24 predictions total across both tasks. Selected trajectories, phase/start indices and random seeds are recorded. The limited sample is diagnostic, not a representative benchmark or a new test split.

The notebook reuses actual best EMA weights, pinned source and the original sampler. It verifies checkpoint/data/split/source/normalizer hashes, then compares loaded normalizers against saved fit-only parameter records. Stored HDF5 RGB is passed without a row flip. No new statistics are fitted using validation observations or actions.

`metrics.csv` separates fit/validation, methods, and executed offsets 1–8 versus remaining offsets. It includes position error in metres, physical SO(3) geodesic error in degrees, raw gripper error, command-sign agreement with class counts, and normalized component errors. Full predictions and per-offset rows are retained. No best-of-two ground-truth selection is used.

Reference methods repeat a fit-only mean action or the previous demonstrated target. Neither reference is a learned robot policy. The previous-target control uses the recorded action immediately before the latest observation, rather than information available in all deployment settings. A demonstration is one valid behavior; action discrepancy alone does not prove an alternate action would fail.

Outputs include action and camera plots per selected window/task, aggregate physical-error and horizon plots, PNG/SVG files, CSV/JSON, Markdown and a standalone HTML report. The ZIP is created before optional inline previews, and contains no model weights or environment caches.

## Interpretation and execution limits

Poor recorded fit-window predictions prioritize loading, normalization, inference and controlled learning checks. A fit/validation gap motivates a generalization or training-budget investigation. Reasonable recorded predictions but failed live behavior prioritize scene/control and closed-loop differences. None uniquely proves a cause or licenses a fixed training duration.

The original training stage used only 1,000 updates per task. A justified extension must explicitly handle schedule/config continuation and preserve old checkpoints; notebook 07 does not silently extend training. Recovery score fitting and calibration remain later stages.

The owner subsequently executed notebook 07 on Kaggle: 24/24 frozen predictions, zero process return code, 194 seconds excluding setup. The unchanged export, displayed metrics and 16 figures are preserved in [the executed diagnostic record](../evidence/2026-12-18-recorded-policy-diagnostic-notebook/README.md); its embedded implementation matches the prepared source. Actual GPU execution was external to the local environment. Sixty local tests pass, including physical rotation units/wrap, deployment offsets, trajectory selection, neutral gripper handling, partial/complete report export and embedded-source consistency. Run source is generated using `scripts/build_policy_diagnostic_notebook.py`.
