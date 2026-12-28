## Observed result and archive correction

The first supplied intermediate output completed Square policy training: step 13888, fresh confirmation 10/10 versus parent 0/10. [Verification](../evidence/2026-12-27-square-baseline-confirmation/README.md). Square score fitting subsequently started; completed scores/calibration/recovery results are pending. A generic active-video filter omitted finalized Square MP4s from the supplied ZIP. Future archive generation recognizes per-seed sidecars; the running notebook does not need to be changed. Use the [final export cell](SQUARE_REPORT_EXPORT.md) from full output after completion. Training code and model settings were not altered by the export repair.

# Independent Square work while the Can comparison runs

The owner explicitly reopened the original Square task. Notebook 17 remains an immutable Can run; preparing this workflow does not change that running source snapshot.

## Notebook 18 inputs and execution

Import [18_square_training_pipeline.ipynb](../notebooks/18_square_training_pipeline.ipynb). Attach only the prepared Demonstrations Dataset and full SG-04 output containing `artifacts/square/best.pt` / `checkpoints.json`. A later valid Square continuation can replace SG-04. Do not attach Can weights/scores/band as Square artifacts. Enable GPU and Internet, check the first cell's Dataset/Square-parent states, then Save Version / Save & Run All once.

Two GPUs allow asynchronous selection on GPU 1 while GPU 0 trains. On one GPU, selection is synchronous between epochs; it does not compete with training activations. Both consume GPU quota. Kaggle's [GPU-usage guidance](https://www.kaggle.com/docs/efficient-gpu-usage) distinguishes interactive and saved batch executions: availability is governed by the account's actual session/resource limits. A second account is not a prerequisite to the workflow. Keep the running saved Can job; avoid accidentally starting another copy of it.

## Stages and gates

1. **Square parent/data/source verification.** Actual files and hashes must agree; Can task identities are rejected. SG-04 starts a new optimizer stage from the verified EMA. A prior compatible fast Square last checkpoint can resume optimizer/EMA state. No claim of exact SG-04 optimizer continuation is made.
2. **Recorded-command Square replay.** Map robot, gripper and SquareNut joints by name, without copying a raw simulator state. Require valid start geometry and at least one successful valid replay. Inconclusive appearance/mapping or a clear replay mismatch skips long training and preserves evidence.
3. **Fast continuation.** Same upstream flow architecture/loss, GPU frame cache, AMP, fit-only normalizer, EMA and applied-update accounting. Defaults: up to two hours or 200 passes, batch 64, LR 1e-4. Training time includes synchronous selection when one GPU is used; setup/confirmation/score/calibration are additional. No success or total-runtime guarantee is implied.
4. **Live selection and fresh confirmation.** Selection seeds 43000–43009; confirmation seeds 44000–44009. Starting and selected snapshots use identical new inference settings: recorded look, 20 sampling steps, fp16 sampling. The before/after table is not directly the historical Square pilot with different settings. Keep selection results separate from fresh confirmation. Errors/missing pairs are explicit; paired differences and Wilson intervals are retained.
5. **Square-only scores.** Only after 6/10 fresh confirmation successes and zero evaluator errors, freeze the selected Square hash and fit logpZO/RND (200 epochs per model by default) on fit trajectories. Held-out data do not update weights. The six-success promotion gate is fixed beforehand and is not a statistical certificate of policy reliability.
6. **Square-only calibration.** Collect in seed order from 45000, at most 500 attempts / two hours by default, until 200 successes. Use first 100 for shape, next 100 for quantile at alpha .05, without failures in the fit. Fewer than 200 successes yields no completed band. All per-trial records/videos are retained. Coverage assumptions do not transfer unchanged after recovery.

Square object/body/grasp access follows the [pinned robosuite 1.5.1 NutAssembly source](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/environments/manipulation/nut_assembly.py). The camera/control-step wrapper is shared, but Square explicitly addresses SquareNut and its contact geometries. Appearance edits affect the NutAssembly class separately from Can's PickPlace class. Unsupported recorded appearance is reported rather than silently called aligned.

## Storage and remaining dependencies

Download `sg-recover-square-pipeline-report.zip`; the notebook writes one after training and refreshes it after downstream stages, before previews. It includes available logs, metrics, raw rows, source identities, images, PNG/SVG curves, before/after confirmation analysis, video and errors. The full saved output retains `artifacts/square/best.pt`, compatible `last.pt`, fitted `scores/square/score-models.pt`, and `calibration/band.npz` only if the respective stages finish. Model/feature `.pt` files are intentionally outside the small report ZIP.

A usable Square baseline, scores and calibration do not themselves complete the seven-method Square recovery/disturbance benchmark. That needs a Square-specific recovery/disturbance runner and independent paired trials after the model gate. The Can band is never a shortcut. If a gate fails, inspect its actual report before deciding the next repair; retain completed stages and do not train on failed evaluation episodes.
