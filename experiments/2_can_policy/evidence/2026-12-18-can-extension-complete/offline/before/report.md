# Frozen-policy recorded-observation diagnostic

Status: completed_diagnostic

No policy training, simulator rollout, recovery or task-success measurement is performed.
Metrics compare generated plans with one demonstrated behavior; alternate valid plans can differ.
Each validation/fit window is selected from a distinct trajectory. The small diagnostic sample is not a benchmark.
Fit-mean and previous-demonstrator-target references are diagnostic controls, not learned policies.
Closing/opening refer to the recorded command sign, not measured actuator or contact state.

| Task | Partition | Method | Position (m) | Rotation (deg) | Grip abs. error | Grip sign agreement |
| --- | --- | --- | --- | --- | --- | --- |
| can | fit | policy | 0.06304 | 14.66 | 0.2397 | 0.938 |
| can | validation | policy | 0.04781 | 11.28 | 0.2799 | 0.900 |

## Interpretation

Poor fit-window predictions call for loading/normalization/inference checks and a controlled learning check. A fit/validation gap motivates a training/generalization investigation. Reasonable recorded-observation predictions with failed live behavior motivate scene/control and closed-loop analysis. These explanations can coexist.
Do not infer grasp success, recovery benefit or a need for a particular training duration from these errors alone.
Predictions and raw metric rows are retained; two stochastic samples are both reported, without ground-truth-based candidate selection.

![can-fit-demo_176-actions](figures/can-fit-demo_176-actions.png)
![can-fit-demo_72-actions](figures/can-fit-demo_72-actions.png)
![can-recorded-observations](figures/can-recorded-observations.png)
![can-validation-demo_133-actions](figures/can-validation-demo_133-actions.png)
![can-validation-demo_143-actions](figures/can-validation-demo_143-actions.png)
![can-validation-demo_159-actions](figures/can-validation-demo_159-actions.png)
![can-validation-demo_182-actions](figures/can-validation-demo_182-actions.png)
![can-validation-demo_188-actions](figures/can-validation-demo_188-actions.png)
![can-validation-demo_27-actions](figures/can-validation-demo_27-actions.png)
![can-validation-demo_3-actions](figures/can-validation-demo_3-actions.png)
![can-validation-demo_50-actions](figures/can-validation-demo_50-actions.png)
![can-validation-demo_66-actions](figures/can-validation-demo_66-actions.png)
![can-validation-demo_99-actions](figures/can-validation-demo_99-actions.png)
![physical-errors](figures/physical-errors.png)
![position-by-horizon](figures/position-by-horizon.png)
