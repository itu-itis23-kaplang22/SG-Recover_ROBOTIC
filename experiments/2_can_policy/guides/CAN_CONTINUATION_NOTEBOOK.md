# Notebook 08: continue Can, compare policies and preserve evidence

## Executed result: run of December 18, 2026 UTC

Notebook 08 completed all phases: Can reached global update 3,500 and improved recorded-observation errors, while matched live success remained 0/3 for both policies. [Complete report and six videos](../evidence/2026-12-18-can-extension-complete/README.md). The full GPU continuation is now externally verified; preparation-time pending statements below are historical. Preserve the saved output for actual new weights; do not repeat training merely to recover this report.

[08_can_continue_compare.ipynb](../notebooks/08_can_continue_compare.ipynb) is a standalone Kaggle workflow implementing the [bounded extension plan](CAN_BASELINE_EXTENSION_PLAN.md). It continues Can only, preserving the original model as the control. It does not fit recovery scores or claim successful manipulation before measured results exist.

## Kaggle steps

1. Create a private notebook. Use **File / Import Notebook / Upload** to import notebook 08.
2. Select **GPU T4 x2** and enable **Internet**. Only GPU 0 trains, but exact restoration requires the original two-device RNG state and matching runtime. Do not select P100 or a different device count for this run.
3. Add **SG-Recover Demonstrations** as a Dataset input.
4. Add the completed **SG-04_MODEL_TRAIN output version** as a Notebook input. It must contain actual `artifacts/can/last.pt`, `can/best.pt`, the completed training metadata and adjacent `upstream-source`. Both original best files must be present for automatic discovery. A report ZIP or exported notebook is insufficient.
5. Keep default settings and `RESUME_STAGE_ROOT = None` for the first run. Attach one prepared Dataset and one original completed training output.
6. Choose **Save Version / Save & Run All once**. Do not also start an interactive duplicate. The work runs in the saved-version container; an unrelated draft session need not show its files.
7. After completion inspect `pipeline-status.json` and `artifacts/summary.json`, keep the **entire saved output version**, and download **sg-recover-can-extension-report.zip** for review.

The initial Can training median was approximately 1.56 seconds/update on T4. The proposed 2,500 updates alone represent roughly 65 minutes under similar conditions. Setup, hash checks, the serialization gate, validation, checkpoint writes and six live episodes are additional. Total runtime can exceed two hours; the two-hour cap applies to the optimization/validation/checkpoint portion, not the entire notebook. No completion time or successful policy is guaranteed.

## One experiment, six explicit phases

1. **Combined-runtime pose-hold preflight:** 20 steps per task, separate from learned-policy outcomes.
2. **Original Can recorded panel:** the six historic notebook-07 windows plus extra declared validation trajectory/phase windows. Every selected window and both prediction seeds are recorded.
3. **Can continuation:** restore full policy, EMA, Adam, scaler, RNG and sampler from verified original `last.pt`; pass a serialized same-next-update exact state/RNG gate; continue up to 2,500 new updates.
4. **Selected checkpoint recorded panel:** identical data, windows, seeds, image convention and metric reductions.
5. **Original-policy live control:** seeds 21001, 21002, 21003, at most 400 cumulative control steps each.
6. **Selected-policy live trials:** the same seeds, budget and corrected interface, with every trial recorded to video.

The live control runs after optimization so learning starts promptly. Both policies are evaluated using the same implementation in the same runtime. Three seeds per policy form a small descriptive comparison, not a reliable benchmark success estimate. Failures and incomplete episodes remain distinct.

## Continuation and selection rules

The original trainer, streaming data and normalization implementations retain their exact recorded source hashes. The new wrapper first constructs and restores under the original identity, then records an explicit transition to a new identity containing parent digest, stage settings and wrapper hash. Its scheduler uses **global step minus 1,000**; 100 stage-local warmup steps reach 3e-5, followed by cosine decay to the bounded stage end. Existing optimizer moments, EMA age and random streams are retained. The new schedule is an intentional intervention, not an unchanged replay of the old exhausted schedule.

A fixed 16-trajectory validation panel is declared before new updates and uses fixed noise. It selects EMA best weights, including the unchanged stage-start EMA as an incumbent. Consequently selected best may remain global step 1,000 even when last reaches 3,500. Selection never uses the live outcomes. The original eight-window validation history is saved separately, so it is not silently mixed with the new panel's curve.

Periodic last checkpoints are written every 250 additional updates; validation/best selection occurs every 500. Source/config/state continuation checks and at least 12 GiB free are required. Best and last are saved atomically with a reserve. The wrapper corrects the inherited training camera preview to show stored RGB without a display flip; training arrays and the pinned original trainer code are unchanged.

## What is preserved

| Output | Purpose |
| --- | --- |
| `artifacts/can/last.pt` | Resumable policy/EMA, optimizer, scaler, Python/NumPy/Torch/CUDA and sampler states, global step and stage lineage. |
| `artifacts/can/best.pt` | Selected EMA inference weights, actual selected step and identity. |
| `checkpoints.json`, `stage-transition.json`, `resume-test.json` | Sizes/hashes, parent/new identities, schedule transition and exact serialization certificate. |
| `training.csv`, `training.jsonl`, `sample-windows.jsonl` | Every canonical completed update, timing/memory/gradients/rate and sampled trajectory windows. |
| `validation.csv`, `validation-windows.json`, `parent-validation.json` | New fixed panel and original historical evidence kept distinct. |
| `offline/before`, `offline/after` | Every generated/reference chunk, per-offset metrics, cohort metrics, camera/action charts and illustrated reports. |
| `live/before`, `live/after` | Every episode outcome, step action/state, full plan, controller/renderer identity, initial/final images and all six videos. |
| `paired-action-changes.csv`, `paired-live-outcomes.csv` | Comparisons matched by window/seed/offset or live seed, preserving status. |
| `comparison-figures`, `report.html`, `report.md` | Training/validation curves, physical-error comparisons and human-readable results. |
| `runtime-code`, `upstream-source`, `process-logs` | Actual implementation, dependencies, upstream license/source and separate phase logs. |
| `pipeline-status.json`, `output-inventory.json` | Explicit phase completion/failure and final small-file hashes with weight references. |

Only **best and last** weight versions are retained, not every historical multi-gigabyte checkpoint. Every completed update and validation record remains in the small logs. This controls output storage while preserving the state needed for continuation and selected-policy evaluation. Original Dataset and weights remain in their durable input versions, referenced by hashes.

The small ZIP contains all small records, plots and videos, excluding `.pt`, `.partial`, environments and caches. **It is not a weight backup.** Keep the full saved output for actual new weights; do not put those multi-gigabyte files in Git. Original source, settings and evidence belong in Git with the small report after review.

## Status and failure handling

- `completed`: full additional update budget and all planned comparison phases finished. Inspect actual success values separately.
- `completed_with_paused_training`: training stopped at its wall cap, and the verified selected best still received comparisons. Check the actual additional/global step counts.
- `failed`: a phase failed. Its log, available records and report ZIP are preserved when the Python process can finalize. No subsequent GPU phases are launched after that failure.

Report rendering is isolated from phase execution; an optional plotting failure does not erase source/metrics or prevent an archive attempt. The final notebook ZIP cell refreshes the final process-log digest before archive creation, then optional inline displays occur. Hard host/session loss can still interrupt finalization; periodic checkpoints reduce lost work but do not replace a durable saved output version.

To resume a paused extension later, keep the original inputs and additionally attach that notebook-08 output. Set `RESUME_STAGE_ROOT` to its `artifacts` directory, leave stage settings unchanged and preserve the same runtime/source identity. Both best and last identities/hashes are checked; the serialization certificate is tied to the stage identity. A new run will repeat comparison measurements, so repeated seeds/windows must not be pooled as new independent evidence.

## Verification boundary

Local CPU tests cover the stage clock and config invariants, distinct panel selections, explicit Can-only/paused checkpoint eligibility, exact pairing, partial/complete report rendering, ZIP exclusion/byte preservation, embedded-source synchronization and the real subprocess orchestrator with clearly labeled replacement child fixtures for success/failure. These fixtures are not training or robot experiments. Actual full-state GPU restore, optimization and modern-simulator execution of notebook 08 were subsequently verified in the archived Kaggle run. All phases completed; the live outcome remained 0/3 for each policy. Local orchestration fixtures and the actual external experiment remain separate evidence categories.
