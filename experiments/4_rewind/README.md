# 4. Rewind and integration

Can the arm return to an earlier pose without resetting the scene, and do all parts work together? Yes. In a test without a learned policy, the arm returned with an error of about 0.11 mm after 30 steps. With the real policy, scores and alarm, all seven methods succeeded on two undisturbed starts (14 of 14 episodes, no alarm).

A dropped can stays where it fell, because a real robot cannot undo that either. In the main comparison the return was less exact: after 30 steps the arm was still a median of 20 mm away from its target.

| Notebook | Purpose |
|---|---|
| [14_physical_rewind_probe](notebooks/14_physical_rewind_probe.ipynb) | Test the rewind alone |
| [15_can_recovery_integration_pilot](notebooks/15_can_recovery_integration_pilot.ipynb) | Run all seven methods without a disturbance |
| [16_disturbance_components](notebooks/16_disturbance_components.ipynb) | First version of the disturbances, later corrected |

Guides: [integration pilot](guides/REAL_RECOVERY_PILOT.md), [disturbances](guides/DISTURBANCE_COMPONENTS.md). Recorded runs are in [evidence](evidence).
