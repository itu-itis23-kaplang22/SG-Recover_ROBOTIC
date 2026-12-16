# Image flow-policy training record

This is offline imitation learning. Validation losses and open-loop action errors are not manipulation success rates.

| Field | Value |
|---|---|
| task | can |
| status | completed_stage |
| completed_steps | 1000 |
| parameter_count | 278006344 |
| device | Tesla T4 |
| elapsed_seconds | 1782.9505062800001 |

## Evidence

- `training.csv`: every optimizer update, gradient norm, learning rate, timing and GPU memory.
- `validation.csv`: fixed held-out windows/noise, EMA flow MSE and ten action-component errors.
- `resume-test.json`: actual serialized checkpoint continuation comparison.
- `checkpoints.json`: sizes, SHA-256, step and identities; last.pt is resumable, best.pt holds EMA evaluation weights.
- `normalizer.json`, `config.json`, `manifest.json`: reproducibility and partition records.
- `dataset-statistics.csv`, `figures/`: dataset summaries and camera/action visualizations.
- `open-loop.csv`, when present: held-out action predictions compared with demonstrations.

## Limits

The original image encoder and flow network are used from a pinned upstream revision. The runtime, streaming loader, fit-only normalization, small-batch optimizer schedule and logging differ from the original training workspace. This is not an exact legacy reproduction.
No simulator rollout success, recovery improvement, calibration coverage or failure-detection accuracy is inferred from these logs.

![action-distributions](figures/action-distributions.png)
![camera-inputs](figures/camera-inputs.png)
![dataset-partitions](figures/dataset-partitions.png)
![example-action-window](figures/example-action-window.png)
![open-loop-example](figures/open-loop-example.png)
![training-dashboard](figures/training-dashboard.png)
![validation-components](figures/validation-components.png)
![validation-horizon](figures/validation-horizon.png)
![validation-loss](figures/validation-loss.png)
