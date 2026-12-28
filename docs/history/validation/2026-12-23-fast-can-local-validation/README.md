# Fast Can training: local implementation validation

All 94 local tests passed, 17 of them new. Two of the new tests compare against the real pinned FAIL-Detect policy code: the faster sampler gives the same actions as the original at 100 steps, and the validation error equals the original loss.

The scripts also ran end to end on a Windows CPU with robosuite 1.5.1 and MuJoCo 3.3.7. The input was three scripted (not human) Can demonstrations recorded in that simulator, and a narrow 24M-parameter version of the policy:

| Check | Result |
| --- | --- |
| Rendering only used frames | Same images and physics as rendering every step; 0.043 s instead of 0.11 s per step |
| Demonstration replay | 2/2 succeeded from states stored with the older gripper names |
| Training, live tests, selection, confirmation | Completed; training loss fell from 1.82 to 1.41 in 28 updates |
| Continuing from its own `last.pt` | Completed |
| Live test process crashing | Training finished and reported the failure |
| Notebook 09 input check | Accepts the output |

**Not established here:** speed and memory on a T4, fp16 behaviour, whether the Kaggle Dataset contains the recorded simulator states, whether human demonstrations replay successfully, and any success of a trained policy. Those need [notebook 10](../../../../experiments/2_can_policy/notebooks/10_train_can_fast.ipynb) on Kaggle. Details: [summary.json](summary.json), [decision 0005](../../../decisions/0005-fast-can-training.md).
