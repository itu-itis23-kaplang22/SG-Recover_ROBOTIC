# Can extension: complete experiment record

Pipeline status: completed

Original checkpoints stay in their saved input. This output preserves new last/best weights, source, configs, logs, diagnostics and live records.
The small ZIP excludes weight bytes. Preserve the full saved output directory to retain resumable training.
Selection uses the declared fixed flow-validation panel, not the live success outcomes. Selected best may be the unchanged stage-start EMA if training does not improve it.
Offline error and command-sign agreement are not task success. Three live seeds per policy are a small descriptive comparison.
Every phase status must be checked: a partial/failed phase is not a completed experiment.

## Executed-offset offline results

| Phase | Partition | Position (m) | Rotation (degrees) | Grip sign agreement |
| --- | --- | --- | --- | --- |
| before | fit | 0.06304287642706186 | 14.663327966497878 | 0.9375 |
| before | validation | 0.04780819464358501 | 11.275560700237133 | 0.9 |
| after | fit | 0.04419185202641529 | 11.27736434233952 | 0.9375 |
| after | validation | 0.03220300592365675 | 7.951935786481819 | 0.91875 |

## Matched live trials

| Seed | Before status | Before success | After status | After success |
| --- | --- | --- | --- | --- |
| 21001 | completed | False | completed | False |
| 21002 | completed | False | completed | False |
| 21003 | completed | False | completed | False |

## Evidence

- `artifacts/can/last.pt`: actual resumable policy/EMA/Adam/scaler/RNG state.
- `artifacts/can/best.pt`: selected EMA evaluation weights; see checkpoint hashes and global step.
- `artifacts/can/stage-transition.json`, `resume-test.json`, `config.json`: parent identity, stage schedule and exact serialization gate.
- `offline/`: full before/after predictions, per-offset errors, aggregate/cohort metrics, camera/action plots.
- `live/`: paired seeded episodes, per-step actions/states, complete plans, images and sample videos.
- `runtime-code/`, `upstream-source/`, `process-logs/`: executed implementation, original license and phase logs.
- `pipeline-status.json`, `output-inventory.json`: explicit phase outcomes and hashes.

Scene equivalence remains unproven. Improvement from this stage does not establish recovery benefit or calibration coverage.

![learning-curves](comparison-figures/learning-curves.png)
![paired-offline-errors](comparison-figures/paired-offline-errors.png)
