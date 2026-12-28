# Executed image-policy notebook: Can stage complete, Square interrupted

The owner supplied `sg-04-model-train.ipynb`. It is retained byte-for-byte as [executed-notebook.ipynb](executed-notebook.ipynb), including saved output and later download-cell errors. Its original SHA-256 is recorded in `inventory.json`. The 17 embedded PNG outputs are also exported without image changes under `notebook-figures`; `figure-index.json` maps each image to its saved cell/output position. `displayed-summary.json` is extracted from the notebook's saved summary display, not copied from the missing later report ZIP.

## Recorded training outcome

| Task | Optimizer steps | Status | Held-out EMA flow MSE | Recorded elapsed time |
|---|---:|---|---:|---:|
| Can | 1,000 / 1,000 | Initial stage completed | 0.12138653 best displayed | 1,336.83 s |
| Square | 250 / 1,000 | Failed at continuation-checkpoint write | 0.398673 at last displayed validation, step 200 | 367.25 s |

Overall status is `failed`: Square could not reserve enough free storage for an atomic replacement checkpoint plus the 1 GiB reserve. This is a storage gate, not the earlier CPU/CUDA restore failure. That earlier failure no longer prevented progress in this run. Can's displayed validation MSE decreased from 1.033132 at step 100 to 0.121387 at step 1,000. Its final ten training rows show approximately 1.11–1.13 s/update and peak allocated GPU memory 5.819 GiB. Validation uses eight fixed held-out windows, so these are limited offline diagnostics rather than broad task-success estimates.

The notebook's embedded trainer source hash matches the recorded executed source identity. Its control flow places the serialized continuation gate before the recorded longer training. The separate `resume-test.json` artifact has not been supplied for this run, so its full contents have not been independently inspected.

The exported notebook also contains later `working`-undefined and missing-active-output errors in download cells. Saved outputs can survive in an exported notebook even when variables/files from their original live session are no longer present. Their presence does not prove that model checkpoint files were retained in a saved version. Actual `.pt` files must be located and verified separately.

## Comparison with the earlier supplied ZIP

These are different runs: the earlier ZIP is `20261216T112539445850Z`, while this notebook displays `20261216T113803327818Z`. The earlier ZIP records the failed restore pilot and cannot substitute for the later run's full artifact directory.

| Artifact | Executed notebook | Report ZIP |
|---|---|---|
| Executed cells and saved displays | Yes | Separate source/log files, not this exact notebook |
| PNG figures | 17 embedded in this later run | 5 standalone in the earlier run |
| SVG figures | Not exported as standalone SVG by the notebook download | Standalone files when generated |
| Complete per-update CSV/JSONL | Selected table tails and progress text are displayed | Complete files available up to the archived run's termination |
| Normalizer, checkpoint metadata, package-resolution logs | Some identities/summaries displayed; not all artifact bytes | Separate files with their exact contents |
| Upstream source and license snapshots | Download instructions and expected hashes in cells | Actual downloaded files retained |
| Model/optimizer weights | No | Excluded from the small report ZIP |

Three embedded PNG files happen to match earlier ZIP images byte-for-byte; this is expected for repeated deterministic Dataset diagnostics and does not make the run histories interchangeable. See `artifact-comparison.json` for the comparison record.

## Next work

Locate and preserve actual saved Can/Square checkpoints; inspect their recorded step/hash before continuation. Inspect free-space use, stale runs, environment caches and checkpoint sizes before choosing a storage fix. Do not remove the last valid checkpoint to make room for a replacement that has not been verified. Complete Square's initial stage, then test the generated policy in live simulation before selecting a longer training budget or fitting frozen score networks.

The stored notebook is evidence, not the editable training template. Future corrections belong in `notebooks/04_train_image_policy.ipynb` and the source scripts; this executed record remains unchanged.
