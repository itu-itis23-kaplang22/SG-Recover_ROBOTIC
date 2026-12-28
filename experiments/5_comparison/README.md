# 5. Recovery comparison

Does choosing the next action with a score raise success after a rewind, compared with a random choice or a simple retry? We found no benefit. [Results, tables and limits](results/README.md)

![Number of successes of 40 starts for each method and condition](../../assets/results.png)

All methods use the same policy, alarm, starts and 400-step budget, and they are identical until the first alarm. The experiment never stopped because of its results.

| Notebook | Purpose | Use it? |
|---|---|---|
| [20_can_corrected_disturbances](notebooks/20_can_corrected_disturbances.ipynb) | Main comparison, parameter variants and gripper follow-up (`MODE`) | **Yes** |
| [20_can_main_gonca](notebooks/20_can_main_gonca.ipynb) | Second half of the main comparison for a second account | Not needed, all starts were covered |
| [17_can_comparison_ablation](notebooks/17_can_comparison_ablation.ipynb), [timing v2](notebooks/17_can_comparison_ablation_timing_v2.ipynb) | First comparison on five starts | Replaced by notebook 20 |
| [19_can_parameter_ablations](notebooks/19_can_parameter_ablations.ipynb), [timing v2](notebooks/19_can_parameter_ablations_timing_v2.ipynb) | Parameter variants | Replaced by notebook 20 |

In the first versions of notebooks 17 and 19, two disturbances did not act as intended: the gripper opened too briefly to drop the can, and the can was moved while the robot already held it. We found this before looking at any comparison result and did not use those results ([decision 0009](../../docs/decisions/0009-corrected-disturbances.md)).

[summarize.py](analysis/summarize.py) rebuilds the tables and figures from [episodes.csv](results/episodes.csv). [analyse_rewinds.py](analysis/analyse_rewinds.py) needs the full run archives, which are too large for Git.
