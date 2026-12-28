# Frozen-policy recorded-observation diagnostic

Status: completed_diagnostic

No policy training, simulator rollout, recovery or task-success measurement is performed.
Metrics compare generated plans with one demonstrated behavior; alternate valid plans can differ.
Each validation/fit window is selected from a distinct trajectory. The small diagnostic sample is not a benchmark.
Fit-mean and previous-demonstrator-target references are diagnostic controls, not learned policies.
Closing/opening refer to the recorded command sign, not measured actuator or contact state.

| Task | Partition | Method | Position (m) | Rotation (deg) | Grip abs. error | Grip sign agreement |
| --- | --- | --- | --- | --- | --- | --- |
| can | fit | fit_mean | 0.29535 | 34.62 | 0.9848 | 0.562 |
| can | fit | policy | 0.06304 | 14.66 | 0.2397 | 0.938 |
| can | fit | previous_demo_target | 0.06059 | 7.30 | 0.1250 | 0.938 |
| can | validation | fit_mean | 0.18587 | 18.33 | 0.9924 | 0.531 |
| can | validation | policy | 0.05010 | 10.20 | 0.1920 | 0.969 |
| can | validation | previous_demo_target | 0.04090 | 5.44 | 0.0625 | 0.969 |
| square | fit | fit_mean | 0.19983 | 46.47 | 1.0000 | 0.500 |
| square | fit | policy | 0.03308 | 13.34 | 0.1348 | 1.000 |
| square | fit | previous_demo_target | 0.02889 | 2.07 | 0.0000 | 1.000 |
| square | validation | fit_mean | 0.11243 | 28.59 | 0.9727 | 0.750 |
| square | validation | policy | 0.05251 | 11.24 | 0.5637 | 0.672 |
| square | validation | previous_demo_target | 0.03152 | 2.39 | 0.0000 | 1.000 |

## Interpretation

Poor fit-window predictions call for loading/normalization/inference checks and a controlled learning check. A fit/validation gap motivates a training/generalization investigation. Reasonable recorded-observation predictions with failed live behavior motivate scene/control and closed-loop analysis. These explanations can coexist.
Do not infer grasp success, recovery benefit or a need for a particular training duration from these errors alone.
Predictions and raw metric rows are retained; two stochastic samples are both reported, without ground-truth-based candidate selection.

![can-fit-demo_176-actions](figures/can-fit-demo_176-actions.png)
![can-fit-demo_72-actions](figures/can-fit-demo_72-actions.png)
![can-recorded-observations](figures/can-recorded-observations.png)
![can-validation-demo_133-actions](figures/can-validation-demo_133-actions.png)
![can-validation-demo_182-actions](figures/can-validation-demo_182-actions.png)
![can-validation-demo_188-actions](figures/can-validation-demo_188-actions.png)
![can-validation-demo_66-actions](figures/can-validation-demo_66-actions.png)
![physical-errors](figures/physical-errors.png)
![position-by-horizon](figures/position-by-horizon.png)
![square-fit-demo_176-actions](figures/square-fit-demo_176-actions.png)
![square-fit-demo_72-actions](figures/square-fit-demo_72-actions.png)
![square-recorded-observations](figures/square-recorded-observations.png)
![square-validation-demo_133-actions](figures/square-validation-demo_133-actions.png)
![square-validation-demo_182-actions](figures/square-validation-demo_182-actions.png)
![square-validation-demo_188-actions](figures/square-validation-demo_188-actions.png)
![square-validation-demo_66-actions](figures/square-validation-demo_66-actions.png)
