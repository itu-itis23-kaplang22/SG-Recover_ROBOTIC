# Saved camera-alignment run: complete small report

Imported the owner's `sg-recover-camera-alignment-report.zip`, run `20261217T203010090665Z`. This differs from the earlier exported notebook's run `20261217T192350758425Z`; retain them as separate records, not independent extra trials. Both use seed 21001 and the same unchanged policies.

All 84 original report members are preserved with original/published SHA-256 identities in [inventory.json](inventory.json). No unrelated host-log lines needed filtering in this archive. The complete original ZIP is retained in the local private archive outside Git. Small videos are included; model weights remain in saved training outputs.

## Measured outcomes

| Task | Outcome | Steps | Plans | Mean instantaneous position difference | Raw grip range | Positive grip commands |
| --- | --- | --- | --- | --- | --- | --- |
| Can | 0/1 | 400 | 50 | 0.03830 m | -1.339 to 0.127 | 2/400 |
| Square | 0/1 | 400 | 50 | 0.04237 m | -1.678 to 1.791 | 174/400 |

These are completed unsuccessful episodes, not runtime failures. The report records Tesla T4 inference and Mesa llvmpipe rendering. The runner and observation-adapter hashes match the source snapshots in this report; their text matches the current implementation. Differences in local/cloud newline encoding are not implementation changes. Upstream files match their pinned source manifest.

The executed adapter includes the RGB row correction. Pose-hold preflight passed. Neither fact establishes complete legacy/modern scene equivalence. Position differences are measured immediately after each action and include motion lag and changing targets; they alone do not diagnose controller failure.

Raw gripper predictions exceed [-1,1] in 25.5% of Can and 41.25% of Square steps. These are pre-formatting commands, not measured actuator force or finger motion. Can's predominantly negative command sign motivates checking gripper predictions on successful demonstrations. Do not add a forced grasp, change clipping or assert the root cause from this record alone.

![Tracking and raw gripper commands](tracking-and-gripper.png)

## Evidence

- [artifacts/summary.json](artifacts/summary.json): terminal status and measured times.
- [derived-diagnostics.csv](derived-diagnostics.csv), [derived-diagnostics.json](derived-diagnostics.json): derived descriptive statistics from all 400 step rows per task.
- `artifacts/<task>-21001/steps.jsonl`, `plans.jsonl`: actual 7D commands/measured positions and complete 16x10 predictions.
- `artifacts/<task>-21001/environment.json`, `renderer.json`: source/modern configuration and GL records.
- [artifacts/verified-artifacts.json](artifacts/verified-artifacts.json): loaded best-checkpoint identities.
- `runtime-code/`, `upstream-source/`: original executed implementations and source license.

## Next intervention

Notebook [07_recorded_policy_diagnostic.ipynb](../../notebooks/07_recorded_policy_diagnostic.ipynb) tests unchanged best EMA policies on four distinct held-out and two fit demonstration windows per task, with two stochastic predictions each. It checks physical action errors, fit-only normalizer consistency and simple reference predictors. It performs no training or simulator rollouts. GPU execution remains pending; local tests validate the metrics, selections, report path and notebook source synchronization.
