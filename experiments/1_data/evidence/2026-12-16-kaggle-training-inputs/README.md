# Kaggle training-input audit

The owner supplied the five-file saved audit archive for run `20261216T103413237451Z`. Original files are retained unchanged. The embedded implementation digest matches its source snapshot, and both data digest records agree with the earlier environment-check report. `inventory.json` records per-file and source-archive digests.

| Task | Fit / validation trajectories | Fit windows | Validation windows | Maximum rotation roundtrip error (rad) |
|---|---|---:|---:|---:|
| Can | 160 / 40 | 17,470 | 4,337 | 1.6914e-7 |
| Square | 160 / 40 | 22,974 | 5,780 | 1.6895e-7 |

Both audits passed. Exported normalizers report fit-only, unpadded statistics; their split identities agree with the audit. Recorded sample membership and dimensions were checked. This report preserves the executed implementation version, which precedes the later addition of fit moment statistics for training diagnostics.

The audit did not train a model, recheck complete HDF5 file digests or establish legacy scene equivalence. Source environment metadata is retained in `summary.json`; its `env_version` field is absent. The separate modern simulator check used robosuite 1.5.1. Full image-policy GPU training, resume verification and manipulation rollouts remain separate validation steps.
