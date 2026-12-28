# Decision 0009: corrected object displacement and gripper opening

Date: December 27, 2026. Status: implemented by Büşra; Gonca found the same problem and prefers this workflow (experiments/5_comparison/guides/TIMING_REVISION.md on the branch gonca/recovery-integration). Results: [final comparison](../../experiments/5_comparison/results/README.md).

## Problem

Notebooks 17 and 19 use a 4 cm object displacement at step 48 and a forced gripper opening at steps 48-51. Replaying the commands of notebook 15's two nominal runs (seeds 30000 and 30001) in the local simulator reproduced the recorded can positions exactly up to step 48, and then showed:

| Condition | Seed 30000 | Seed 30001 |
| --- | --- | --- |
| Object displacement, step 48 | Can already held; pushed into a finger, thrown at up to 4.5 m/s, ends on the floor | Can already held; thrown at 2.6 m/s, stays on the table about 17 cm away |
| Gripper opening, 4 steps | Can never dropped; the replay still succeeds | Can never dropped; the replay still succeeds |

The simulated gripper changes its command by 0.2 per step, from +1 (closed) to -1 (open), so four steps do not open it. A can on the floor cannot be recovered by any method. **Do not draw conclusions from these two conditions in notebooks 17 and 19.** Nominal, camera shift and initial pose shift are not affected.

## Corrected rules

1. **Object displacement:** still 4 cm once, but at step 24, before the grasp. If the can is already held, it is not moved, and the episode records a skip.
2. **Gripper opening:** eight steps, once, starting at the first step from 48 on at which the can is held. A fixed step would miss runs that grasp later: one of the two runs grasps at step 45.
3. The event clock still counts every physical step, including rewinds, and a rewind never repeats an event.

All methods act identically until the first alarm. If an alarm comes before the gripper event, the event can start at a different step for different methods, because it waits for a grasp. The start step is saved in `disturbance-events.json`.

## Checks

- **Corrected scene, same two runs:** the can is dropped in both gripper runs. The displaced can stays on the table at up to 0.3 m/s, and the recorded commands then miss it.
- **Length of the gripper fault:** starting at steps 48, 56, 64 and 72, eight steps released the can in 7 of 8 replays and six steps in 2 of 8. The exception starts just before the can is placed.
- **Shift safety:** on 40 other starts (seeds 70000-70039), with the robot still, the can stayed where it was put after a 4 cm shift in y (displacement) or x (initial pose).

The replays repeat recorded commands. How the policy reacts, and whether recovery helps, needs the real runs.

## Consequences

- [Notebook 20](../../experiments/5_comparison/notebooks/20_can_corrected_disturbances.ipynb) runs the seven methods with these rules. `repair` (default) repeats only the two conditions on notebook 17's five starts, 70 episodes. `main` runs all five conditions on up to 50 new starts from seed 56000 and stops only on time, at most five hours. `ablations` repeats notebook 19's twelve variants, 300 episodes. Every mode uses several robot processes per GPU, because rendering runs on the CPU.
- The problem was found from nominal runs, before looking at any result of notebooks 17 or 19.
- `disturbances.py` and notebooks 16, 17 and 19 stay unchanged as records of what ran. In notebook 19 the problem affects 72 of the 180 planned runs.
- The initial pose shift is still not verified to lie outside the training range, which the proposal asks for.
