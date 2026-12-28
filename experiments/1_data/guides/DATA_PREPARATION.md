# Where the data lives and how to prepare it

## Current source

The demonstrations are hosted in the [official Diffusion Policy training archive](https://diffusion-policy.cs.columbia.edu/data/training/). They are not included in the Git repository and have not been downloaded to this project's local machine.

| Required member | Uncompressed size | Compressed member size |
|---|---:|---:|
| `robomimic/datasets/can/ph/image_abs.hdf5` | 2,010,694,944 bytes | 575,876,716 bytes |
| `robomimic/datasets/square/ph/image_abs.hdf5` | 2,603,429,840 bytes | 490,572,463 bytes |

The full ZIP is 84,754,919,326 bytes. Only the two listed members are needed. The new preparation utility uses HTTP Range requests to stream their compressed data directly into decompressed files, without saving the complete archive or a second compressed copy.

## Recommended Kaggle workflow

1. Import [01_prepare_dataset.ipynb](../notebooks/01_prepare_dataset.ipynb) into a new private Kaggle notebook.
2. Set Accelerator to None/CPU and Internet to On.
3. Use Save Version > Save & Run All. This runs a fresh CPU job and retains the resulting output version. An interactive run followed by a fresh saved run may download again.
4. Wait for preparation to complete and inspect `manifest.json`. If status is `needs_review`, resolve the listed audit issues before training.
5. From the saved version's Output tab, choose Create Dataset and select `sg-recover-dataset`. Name it SG-Recover Demonstrations and keep it Private.
6. Attach the exact Dataset version to subsequent notebooks as input. Record its identifier/version in the training run manifest.

The notebook is self-contained and requires no private GitHub token. The earlier `00_kaggle_preflight.ipynb` records runtime/metadata only; `01_prepare_dataset.ipynb` performs the actual selected-file download and audit.

Regenerate the embedded implementation after editing the library with `python scripts/build_data_notebook.py`.

## Output structure

```text
/kaggle/working/sg-recover-dataset/
  can/ph/image_abs.hdf5
  square/ph/image_abs.hdf5
  splits/can.json
  splits/square.json
  manifest.json
  README.md
```

The two HDF5 files occupy about 4.61 GB. Split JSON files are written only after a passing audit. After creating and attaching a Kaggle Dataset, the versioned files are available below `/kaggle/input/<dataset-slug>/`.

## Integrity, audit and restart behavior

- Require exact HTTP 206/Content-Range responses; never consume a full-response fallback.
- Bound individual reads and total transfer, including retries.
- Use source ETag/Last-Modified for conditional ranges when available.
- Check free space for remaining uncompressed files plus a 2 GiB reserve before extraction.
- Publish a completed filename only after ZIP length/CRC validation; compute SHA-256 while writing.
- Computed SHA-256 is a local reference for subsequent validation, not an independently supplied upstream digest.
- Recheck existing completed files before reuse; never overwrite an invalid existing final file.
- Restart an interrupted unverified member. Verified completed task files can be reused in the same retained filesystem.
- Audit every trajectory's action shape/finite values, observation shapes, action provenance and positive task-success reward evidence. The original delta-controller flag may remain in an officially converted absolute-action file: the upstream converter replaces actions without rewriting environment metadata. Accept this only with explicit CRC-verified selected official member provenance; retain the warning and original metadata. Otherwise require confirmed absolute-action metadata.
- Generate disjoint 160/40 whole-trajectory IDs with seed 1103 without modifying HDF5 masks.
- Report unexpected schemas as `needs_review`; do not silently claim the data is training-ready.

## Execution status

The extractor is covered by offline fixture tests. A bounded live probe checks small real HDF5 headers; this is not a full multi-gigabyte Kaggle execution. Full preparation, model-adapter equivalence and training remain unverified until those stages run.

For a machine with sufficient space and installed data dependencies:

```bash
python -m pip install -e ".[data]"
python scripts/prepare_dataset.py --output /adequate/storage/sg-recover-dataset
```
