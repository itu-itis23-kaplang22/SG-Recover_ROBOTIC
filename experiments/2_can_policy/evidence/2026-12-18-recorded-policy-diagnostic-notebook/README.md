# Executed recorded-observation policy diagnostic

The separate saved-run ZIP has subsequently been imported and independently verified in [the complete report record](../2026-12-18-recorded-policy-diagnostic-saved-run/README.md). Pending-archive descriptions below retain the state at notebook import.

The owner supplied `sg-07-org.ipynb`, run `20261218T101542206861Z`. All five code cells executed with no notebook errors. The subprocess returned zero and completed all 24 planned frozen predictions in 194.00 seconds, excluding bootstrap. The notebook reports a 3.49 MB ZIP. The separate original report archive is not yet supplied.

The unchanged notebook, 16 decoded original PNG figures, displayed summary and displayed metrics are preserved here. [inventory.json](inventory.json) records SHA-256 identities; [figure-map.json](figure-map.json) maps PNGs to the runner's sorted preview filenames. Displayed table values are rounded to the notebook's six-decimal representation, not substitutes for full-precision metric/prediction artifacts.

## Recorded results

Executed offsets 1–8; two stochastic predictions on four distinct validation and two fit trajectories per task.

| Task | Partition | Position error (m) | Rotation error (degrees) | Gripper command-sign agreement |
| --- | --- | --- | --- | --- |
| Can | fit | 0.063043 | 14.663328 | 0.937500 |
| Can | validation | 0.050099 | 10.196797 | 0.968750 |
| Square | fit | 0.033083 | 13.339247 | 1.000000 |
| Square | validation | 0.052508 | 11.236653 | 0.671875 |

Validation position errors for the fit-only constant action are 0.185867 m (Can) and 0.112426 m (Square). The generated policies improve substantially over this reference. The previous-demonstration-target reference has lower validation position errors, 0.040901 m and 0.031519 m respectively. This short-horizon control benefits from temporal persistence and is not itself a deployment success result.

Can validation closing-sign agreement is 1.0 on 30 generated action offsets; Square's is 0.5625 on 48. These offsets are correlated across horizons and two draws of the same windows, not independent grasp trials. They do not imply successful finger closure, force or stable object contact. No task-success accuracy is measured in this notebook.

## Interpretation

The network has learned nontrivial recorded-observation behavior. The identity and fit-normalizer comparison gates passed, and the original 1,000-step best checkpoints were used. This narrows concerns about a grossly wrong loaded checkpoint/normalizer, without validating every upstream training or deployment assumption.

Recorded predictions still differ from demonstrations by several centimetres and roughly ten degrees on these selected validation windows. Square's gripper behavior is also inconsistent. In the first draw for validation `demo_182`, the demonstrated command is positive across the window while the prediction remains negative through several early executed offsets, then changes sign. This is a concrete timing/sign mismatch for that sample, not proof of a single global cause. In `demo_188`, the prediction remains positive but is weaker than the demonstrated command; final applied actuator behavior is not measured here.

The larger Square fit/validation position difference motivates a learning/generalization investigation. Since the two partitions contain different trajectories/phases and only two/four windows, it is not a controlled estimate of an overall generalization gap. Can's selected fit errors exceed validation errors; therefore these results do not establish general overfitting.

The prior live Can run produced positive commands in only 2/400 steps, whereas these recorded validation windows correctly predict closing signs. It would be inaccurate to conclude the network is universally unable to issue a close command. Live scene differences and closed-loop drift remain possible contributors. A pose-hold pass and this offline check do not prove full simulator equivalence.

## Evidence and next decision

- [executed-notebook.ipynb](executed-notebook.ipynb): unchanged owner export, including displayed GPU/source/checkpoint identities.
- [displayed-summary.json](displayed-summary.json): completed diagnostic and verified artifact records.
- [displayed-metrics.csv](displayed-metrics.csv), [displayed-metrics.html](displayed-metrics.html), [displayed-metrics.txt](displayed-metrics.txt): the displayed executed-offset table.
- `figure-01.png` through `figure-16.png`: original embedded figures.

Finish saving the output version and import `sg-recover-policy-diagnostic-report.zip`. It contains full predictions, selected-window records, per-offset metrics, normalizer copies, runtime/source snapshots and complete precision. The notebook filename/root label is not a new manipulation experiment: the actual summary kind is `recorded_observation_policy_diagnostic`, with no simulation or training.

The next intervention should target baseline quality, retaining the existing checkpoints as controls. A bounded training extension is now motivated by measured action errors and the short original budget, but its schedule/continuation and evaluation gates need explicit handling. Continue auditing live scene/control compatibility; do not claim that longer training alone will resolve the live failures. Do not repeat this completed diagnostic merely to regenerate saved files.
