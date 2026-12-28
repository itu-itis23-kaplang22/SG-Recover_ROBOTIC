# First full-policy GPU attempt: failed continuation gate

Run: `20261216T112539445850Z`. The owner supplied the 61-file small report archive. It contains five PNG figures, one SVG figure, tables, reports, source/license records and logs, but no checkpoint weights. All files were inspected by type; camera inputs and the training dashboard were visually inspected. The original archive is preserved privately and its digest is in `inventory.json`.

## Observed results

- Dataset hashes and input audits passed; dependency installation and training imports passed with CUDA available.
- The full model instantiated with 278,006,344 parameters on Tesla T4, using GPU 0 of two visible devices.
- The retained/canonical Can history contains optimizer step 1: flow loss 1.51365355, pre-clipping gradient norm 13.92643, step time 5.22037 s, and peak allocated GPU memory 5.42587 GiB. These are startup measurements, not steady-state throughput or evidence of convergence.
- The pilot wrote a 4,448,702,388-byte continuation checkpoint; its recorded SHA-256 is retained. The small ZIP does not include that file, so its bytes cannot be independently verified from this archive.
- The uninterrupted reference update ran before checkpoint reload. The reloaded attempt failed before its next optimizer update; the in-memory counter had returned to step 1. Replayed JSONL rows are diagnostic, not additional canonical training steps.
- Final status is `failed`; the continuation comparison did not pass, validation/open-loop results were not produced, and Square training did not start.

## Diagnosis and correction

The upstream normalizer's custom `_load_from_state_dict` replaces its ParameterDict using clones of the CPU-mapped checkpoint tensors. Its normalization then moves observations to those parameters' device. The image encoder remains on CUDA, producing the observed CPU-input/CUDA-weight mismatch after restore.

The updated training wrapper moves both complete policy and EMA modules to CUDA after state loading, checks all parameter/buffer devices and saves `restored-device-placement.json` before restoring optimizer/RNG state. The corrected continuation must still be rerun on GPU; no successful resume result is claimed yet.

Original evidence images are unchanged. The original one-point line chart appears empty because no point marker was drawn; future dashboards now mark a single observation. Future camera titles are shortened to avoid overlap. These presentation fixes do not change numerical history.

## Publication handling

The complete raw ZIP is stored outside Git. Two published environment logs omit unrelated host-package-list lines under the repository publication preference. The inventory separately records original and published hashes and omission counts. Training metrics, traces, model/source files and image bytes are unchanged. The original upstream license and source attribution are preserved.
