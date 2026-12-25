# Independent work while policy artifacts are unavailable

Use [notebook 16](../notebooks/16_disturbance_components.ipynb) in a private Kaggle notebook, **Accelerator None / CPU**, Internet on, **no inputs**. Save Version / Save & Run All once. Download **sg-recover-disturbance-probe-report.zip** after the saved run completes. This is independent of notebook 15 and does not require SG-10/SG-09 access, a Dataset or a calibration band.

The five fresh scenes share seed 1103 and scripted hold/return commands. Each receives 100 physical steps, including a 30-step lift/traverse/return at zero-based cumulative steps 40–69. This exercises the proposed disturbance mechanics during physical return without claiming learned recovery.

| Condition | Provisional component setting | Required mechanics check |
| --- | --- | --- |
| nominal | No scene/command intervention | No disturbance events |
| object_displacement | At cumulative step 48, translate Can +4 cm in world y | Exactly one named object translation, including during rewind |
| initial_pose_shift | At episode initialization, translate Can +4 cm in world x | One initialization event; no restoration/reapplication on observation refresh |
| gripper_open | Force command -1 at cumulative steps 48–51 | Four applied open commands, requested commands preserved in logs; other action coordinates unchanged |
| camera_shift | Agentview world position +10 cm in z | One initialization edit, persistent camera pose throughout the episode |

The wrapper `DisturbedCanScene` maintains its own cumulative physical counter. Every underlying scene step, including physical return, advances it once. Observation/history refresh and recovery task-phase rewinds do not reset this counter or reapply the event. Only an initial episode reset clears the schedule. It consumes no policy randomness. The wrapper stores requested and applied commands separately; later integration telemetry must retain both when a gripper fault overrides a policy command.

Only the named `Can_joint0` position is edited for object disturbances; orientation and instantaneous velocity are preserved. The object subsequently evolves through physics. Camera shift supports only world-mounted agentview; body-mounted local coordinates are rejected. Repeated initialization of the same wrapper uses the original camera baseline and does not accumulate another 10 cm. Position changes are bounded by a provisional coordinate envelope; this is not a certified collision-free placement test.

Initial +4 cm translation is **not yet verified outside the training distribution**. Fitting-data bounds, geometry/contact checks, severity, timing and throughput need real-data/policy pilots before locking the main experimental grid. The current `configs/protocol.json` is not silently filled with these provisional test values. A Can-only mechanics probe does not decide whether Square remains in the final project scope.

Each condition records video, initial/final RGB, actual EEF/object/camera positions, contact count, actual finger joints, requested/applied gripper command, event times, checks, CSV/JSONL and PNG/SVG traces. A separate `task_success` field is descriptive for a scripted scene and is not required for component success. The module does not contain a learned policy, failure detector or conformal band. A pass establishes tested mechanics, not detector accuracy, manipulation success or score-guided recovery benefit.

Local tests exercise one object event inside the real recovery engine's rewind, exact gripper-fault duration, unchanged other command components, persistent/idempotent camera shift, forbidden body-camera frames, rejected object envelopes, unchanged policy random stream and source/ZIP notebook contracts. Real simulator execution of this new five-condition workflow remains pending until its cloud report is inspected. Notebook-14 physical rewind evidence remains preserved separately.

When the selected model/score/band inputs arrive, finish notebook 15's input gate and nominal integration pilot. Then connect the validated disturbance wrapper to paired learned-policy pilots, retain actual interventions in telemetry, and lock the experiment parameters before main evaluation.
