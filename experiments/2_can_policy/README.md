# 2. Can policy

Can an image policy learn to put the can into its bin? Yes, after several failures. The final policy (step 10,300) succeeded in 17 of 20 new starts and later in 200 of 235 calibration runs (85.1%, 95% interval 80-89%).

| Policy | Live success | Note |
|---|---:|---|
| Step 1,000 | 0/3 | Camera images were first fed upside down |
| Step 3,500 | 0/3 | The error on recorded data had fallen from 4.78 to 3.22 cm |
| Step 3,500, look of the demonstrations | 5/20 | The scene now looks like the training images; sampler and starts also changed |
| **Step 10,300** | **17/20** | Batch size 64, chosen by live success |

The main lesson is that a lower error on recorded data does not mean that the robot can do the task. We therefore chose the weights by running the robot on separate starts.

| Notebook | Purpose |
|---|---|
| [04_train_image_policy](notebooks/04_train_image_policy.ipynb) | First training, both tasks |
| [05_policy_rollout_pilot](notebooks/05_policy_rollout_pilot.ipynb) | First live test |
| [06_camera_alignment_pilot](notebooks/06_camera_alignment_pilot.ipynb) | Fix the upside-down images |
| [07_recorded_policy_diagnostic](notebooks/07_recorded_policy_diagnostic.ipynb) | Compare predictions with recorded actions |
| [08_can_continue_compare](notebooks/08_can_continue_compare.ipynb) | Continue to step 3,500 |
| [11_can_replay_diagnostic](notebooks/11_can_replay_diagnostic.ipynb) | Replay human commands: 3/3 succeeded, so the simulator was not the problem |
| [12_can_matched_policy_comparison](notebooks/12_can_matched_policy_comparison.ipynb) | Human commands (3/3) and policy (0/3) from the same starts |
| [13_can_appearance_comparison](notebooks/13_can_appearance_comparison.ipynb) | Compare scene looks (interrupted, partial result) |
| [10_train_can_fast](notebooks/10_train_can_fast.ipynb) | **Final training with live selection** |

Final weights: SHA-256 `2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd`, valid with the look of the demonstrations and 20 sampling steps. The reasons for the final training setup are in [decision 0005](../../docs/decisions/0005-fast-can-training.md). Details are in [guides](guides), and recorded runs are in [evidence](evidence).
