# Combined image-policy training notebook

Use [04_train_image_policy.ipynb](../notebooks/04_train_image_policy.ipynb) with a private Kaggle GPU session, Internet enabled and the prepared demonstration Dataset attached. Start a saved execution with Save Version / Save & Run All. Notebook 03's input audit is included; a separate CPU run is optional.

## What runs

1. Probe the installed CUDA Torch/torchvision pair.
2. Create an ephemeral uv virtual environment inheriting the host CUDA stack, with exact constraints protecting Torch, torchvision, NumPy, HDF5 and SciPy. Save package-resolution and installation logs.
   Build egl_probe with explicit CMake 3.31.6/setuptools 80.9.0/wheel 0.45.1 before robomimic installation. The original package can fail with CMake 4. Save verbose native-build output; the actual GPU-host build remains a runtime gate.
3. Download only required FAIL-Detect source files, configurations and original license from revision `b758e55f7c0c988188f2e4876ffc03ae8a3c30ed`. Verify every file against [the source manifest](../../../environments/training-upstream-source.json).
4. Audit both real-data input pipelines and verify complete file digests against preparation records.
5. Instantiate the full original image encoder and flow U-Net with the task configuration (including down dimensions 512/1024/2048). Use fit-only normalizers, the fixed 160/40 split and streaming image reads.
6. Perform actual optimizer updates and a serialized checkpoint-resume test. The uninterrupted and reloaded next update must produce exactly matching numerical model/EMA/Adam/scaler/RNG state and loss. Observational timing fields are excluded from that comparison.
7. Continue the configured initial training stage, Can then Square, on GPU 0. Defaults: 1,000 optimizer steps/task, batch 1, eight gradient accumulation steps, AdamW at 1e-4 with 100-step warmup/cosine decay, AMP, EMA and gradient clipping at 1.0.
8. Save measured metrics, figures, reports, a complete last continuation checkpoint, best EMA evaluation weights and a small downloadable report ZIP. Fit windows are sampled with replacement; exact sampled identities and sampler RNG state are retained.

The three-hour wall budget is checked between optimizer updates and before starting another task. Final validation, checkpoints and report generation can add time. A paused stage must resume from its recorded state. A completed stage is not a claim of convergence or equivalence to the original 800-epoch schedule.

AMP starts at scale 1024. Detected gradient overflow lowers the scale and retries at most eight times without counting a skipped Adam update as a completed optimizer step. Retry counts/time are logged and included in effective throughput; other nonfinite failures stop the run.

## Records and visualizations

| Artifact | Meaning |
|---|---|
| `training.csv`, `training.jsonl` | Every optimizer update: flow MSE, pre-clipping gradient norm, learning rate, timing, throughput, allocated/reserved GPU memory, AMP scale, EMA decay |
| `sample-windows.jsonl` | Task-local training demonstration/start identities per sampled microbatch |
| `validation.csv` | Fixed held-out windows, fixed flow noise/timestamps; EMA loss and ten component errors |
| `validation-horizon.csv` | Held-out error over all 16 action indices |
| `dataset-statistics.csv` | Trajectory/step counts and length summaries by partition |
| `action-distributions.csv` | Raw action component distributions by partition; diagnostic only |
| `validation-windows.json` | Held-out example identities, never sampled by the training iterator |
| `normalizer.json` | Fit-only ranges, moments, trajectory IDs and split digest |
| `figures/` | Training dashboard, validation/component/horizon plots, trajectory lengths, action distributions, camera inputs and an open-loop generated action window |
| `open-loop.csv` | One held-out generated action window versus its demonstration, by component and horizon index |
| `report.md`, `report.html` | Per-task report with figures; HTML embeds its images for export |
| `resume-test.json` | Real serialized continuation comparison |
| `last.pt` | Model, optimizer, EMA, scaler, global step, best validation score, histories and Python/NumPy/sampler/Torch/CUDA RNG states |
| `best.pt` | Best EMA policy weights, normalizer, config and provenance for evaluation; not a continuation checkpoint |
| `checkpoints.json` | Checkpoint digests, sizes, step and source/config/runtime/data/split identity |
| `task-comparison.csv` | Descriptive stage summary across tasks; not a task-success ranking |

The report ZIP excludes checkpoint weights and partial files. Keep `.pt` files in a saved notebook output version, verify their presence/size, and attach that version to continue. Set `RESUME_ROOT` to its `artifacts` directory. Exact runtime/GPU/source/config/data/split identities must match; changing the planned step budget changes the schedule and is not accepted as an exact continuation. Best weights are carried forward when resuming.

## Source metadata correction

The supplied real input-audit report shows `control_delta=true` in the original HDF5 environment metadata. The pinned upstream `diffusion_policy/scripts/robomimic_dataset_conversion.py` copies the HDF5 and overwrites only `actions`; it does not rewrite `env_args`. Its `common/robomimic_util.py` generates absolute controller goals using a separate absolute controller. Thus this retained flag alone does not classify the converted action arrays. Raw files are preserved.

The data-preparation audit now permits this documented legacy flag only with explicit provenance from the CRC-verified selected official `image_abs` member; otherwise the strict metadata check still blocks splitting. This is covered by a regression test. The training-input report records the flag and representation basis without pretending scene equivalence is established.

## Validation limits

Offline input checks passed on the supplied real Dataset. Local unit checks cover data transforms, partition isolation, schema/provenance guards, scheduler continuation and real CSV/figure/report export. The first full-policy GPU attempt passed bootstrap and reached optimization, then failed checkpoint continuation because the custom upstream normalizer loader recreated CPU parameters. See [the preserved attempt](../evidence/2026-12-16-kaggle-training-attempt-01/README.md). Restore now remaps the complete policy/EMA and records device placement; that corrected continuation has not yet run on GPU. The local core runtime has no Torch/CUDA. Runtime gates stop on unsupported imports, nonfinite values, deterministic-kernel failures, insufficient space or CUDA memory errors. Logs and earlier valid checkpoints are retained.

The original policy implementation is retained; runtime versions, streaming loading, fit-only statistics, gradient clipping, mixed precision and the initial training schedule differ from the legacy workspace. The wrapper corrects the task label alias in the original action-dimension lookup. Full inference/observation parity with a trained reference policy and legacy/modern scene equivalence remain unverified.

Training and held-out flow losses are offline imitation metrics. One generated action chunk is an open-loop diagnostic. Neither establishes manipulation success, failure-detection quality, recovery benefit or conformal coverage. Those require later closed-loop evaluation, fit-only logpZO/RND training, fresh successful calibration rollouts and the locked paired experiment protocol.
