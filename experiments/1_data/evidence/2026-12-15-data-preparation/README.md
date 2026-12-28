# Selective data-preparation validation

## Scope

The new implementation prepares only Can/Square PH absolute-action HDF5 members using bounded HTTP ranges. It streams decompressed output, checks ZIP length/CRC, computes SHA-256, audits the source schema/success evidence and writes seeded whole-trajectory splits after a passing audit.

## Evidence

- [Test output](tests.log): all 33 tests passed, including ten new extraction, integrity, disk-space, schema and restart checks.
- [Live source probe](live-prefix-probe.json): 12,389 payload bytes transferred in 12 small range requests. The first 64 uncompressed bytes of each selected member matched the HDF5 signature.
- The probe did not download either complete HDF5 file or check its complete CRC. It is not a full cloud preparation result.
- [Data preparation notebook](../../notebooks/01_prepare_dataset.ipynb) is self-contained and its embedded implementation is generated from the library.

## Pending

Execute the notebook on Kaggle CPU, validate the full manifest and actual HDF5 audit, and create a private versioned Dataset. No full local dataset download or model training was performed.
