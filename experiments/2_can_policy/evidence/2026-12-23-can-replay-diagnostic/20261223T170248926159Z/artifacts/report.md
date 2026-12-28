# Can interface diagnostic: recorded actions, no learned policy

Verdict: replay_success_observed

No training is started by this notebook, for any verdict. Review the records before deciding what to change.
Starts are checked for end-effector position/orientation, finger joints and Can free-joint pose. Thresholds are diagnostic settings, not a proof of complete scene/dynamics equivalence.
Named initial velocities are transferred; robot/gripper/Can joints are the explicitly restored subset. Legacy XML is recorded but never loaded blindly into the modern simulator. Controller hidden state, static geometry and remaining scene elements are not reconstructed from the old XML.

| Demo | Recorded success | Status | Start matched | Replay success | Steps |
| --- | --- | --- | --- | --- | --- |
| demo_176 | True | completed | True | True | 133 |
| demo_152 | True | completed | True | True | 116 |
| demo_35 | True | completed | True | True | 108 |

## Interpretation

- Inconclusive: missing state/model fields, replay errors, unverified demonstration labels or failed start alignment. Fix/inspect these before a long training run.
- Replay failure under the tested mapping: investigate controller/frame/scene/dynamics differences. Open-loop failure alone does not isolate one cause.
- Replay success observed: recorded actions succeeded in at least one checked start. Then compare policy behavior from equally controlled starts; do not infer a policy success rate from this replay.
- Grasp contact, actual finger joint positions, object position/height and target tracking are recorded separately from raw gripper commands.
- Stored-reference videos always show the original recorded RGB, without a row flip; live OpenGL RGB is row-reversed exactly once for display.

![Replay dashboard](replay-dashboard.png)

![demo_176 stored above live](demo_176/start-comparison.png)
![demo_176 telemetry](demo_176/tracking.png)
![demo_152 stored above live](demo_152/start-comparison.png)
![demo_152 telemetry](demo_152/tracking.png)
![demo_35 stored above live](demo_35/start-comparison.png)
![demo_35 telemetry](demo_35/tracking.png)
