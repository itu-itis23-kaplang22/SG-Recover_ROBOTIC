# Initial training completed for both tasks

Run `20261216T135248928797Z`. The owner supplied a 4.26 MB report ZIP containing 103 files, including 18 PNG and eight SVG figures. The archive contains no model weights. The original ZIP is retained privately; original/published digests and any unrelated host-package-line omissions are documented in `inventory.json`.

| Task | Optimizer steps | Best fixed-window EMA flow MSE | Serialized continuation test |
|---|---:|---:|---|
| Can | 1,000 | 0.12138653 | Passed, exact numerical-state/RNG digest match |
| Square | 1,000 | 0.11509893 | Passed, exact numerical-state/RNG digest match |

The two training CSVs each contain exactly 1,000 canonical sequential optimizer-step records. Both task manifests report `completed_stage`; the overall summary also reports `completed_stage`. Executed project-source hashes and downloaded upstream-source hashes were checked against the recorded identities. This is completion of the configured initial stage, not convergence or robot task-success evidence.

## External weights to preserve

Under the saved notebook output run directory, retain all four files:

- `artifacts/can/best.pt`: 1,112,201,407 bytes; EMA evaluation policy.
- `artifacts/can/last.pt`: 4,449,175,116 bytes; full training continuation.
- `artifacts/square/best.pt`: 1,112,201,407 bytes; EMA evaluation policy.
- `artifacts/square/last.pt`: 4,449,175,116 bytes; full training continuation.

The four files total approximately 11.12 GB (10.36 GiB). Their recorded hashes are in each task's `checkpoints.json`. The report ZIP contains metadata about them, not their bytes; their presence and digest in durable saved cloud outputs still need independent verification. Keep weights outside Git. Downloading the two best policies is optional for local inference; preserving the two last states is required for exact training continuation. The supplied report is sufficient for archiving these training metrics and visualizations, but cannot reconstruct the trained weights.

Next: preserve/verify external weights, then run a closed-loop policy/scene compatibility pilot and measure task success before choosing a larger training budget or fitting frozen score models.
