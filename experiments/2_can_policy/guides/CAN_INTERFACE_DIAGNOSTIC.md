# Gonca's next task: Can interface diagnosis on CPU

Use [notebook 11](../notebooks/11_can_replay_diagnostic.ipynb). Büşra owns the fast training workflow; this separate notebook diagnoses data/simulator alignment and never launches training. It needs **only the prepared SG-Recover Demonstrations Dataset**, no policy weights or notebook-08 output.

## Kaggle instructions

1. Create a private notebook and import `11_can_replay_diagnostic.ipynb` using File / Import Notebook / Upload.
2. Set **Accelerator: None (CPU)** and turn Internet on.
3. Add exactly one version of **SG-Recover Demonstrations** as an input. No other input is required.
4. Keep the defaults (three Can fit demonstrations), and use **Save Version / Save & Run All once**. Do not also start an interactive duplicate.
5. When it finishes, download **sg-recover-can-replay-diagnostic-report.zip** from that saved version's Output section and share it for diagnosis. Keep the saved output version.

The notebook uses an isolated Python 3.12.3 runtime under /tmp and the previously verified modern simulator package family, with HDF5/video/report dependencies. Setup and CPU rendering take time; no GPU or learned policy is needed. Real execution of this new combined workflow remains pending until the cloud result is inspected.

## What it records

For each demonstration it preserves the recorded RGB reference movie, then attempts a modern-scene replay with the source absolute 7D actions. It maps only the named robot, gripper and Can joints after checking source XML/state dimensions; it also transfers their named initial velocities. It never loads an old flattened state or XML blindly into a different simulator.

Start checks compare end-effector position and orientation, the two finger joints, and Can free-joint position/orientation. Current explicit diagnostic tolerances are 1 cm, 5 degrees and 2 mm respectively; these are not universal validity standards. Source/live camera frames, pixel differences, world camera transforms, source XML and available modern XML are recorded for inspection.

Per-step CSV/JSONL records include the actual end-effector and Can positions, actual finger joints, raw gripper/7D commands, contact count, grasp flag, object height, reach distance, commanded-target tracking and differences from the recorded next end-effector position. Camera/action figures and a standalone HTML/Markdown report accompany the videos.

## How to use the outcome

- **Inconclusive start/replay:** inspect missing fields, errors or failed start checks before a long model run.
- **Replay failure under the tested mapping:** investigate controller reference state, observation/action frames, geometry and dynamics. A failed open-loop replay does not uniquely prove that the entire simulator is wrong.
- **Replay success observed:** recorded commands can succeed in the checked conditions. Next compare the learned policy from equally controlled starts and investigate learning/closed-loop drift.

Robot/gripper/Can state transfer does not reconstruct every static body, all other objects or controller hidden state. Those limits are explicit in the output. This is an interface control, not a policy benchmark. Fit trajectories are used for debugging, not held-out evaluation. No result authorizes training automatically; review first.

## Persistence and verification

Available source, source identities, requirements/resolved versions, setup errors, episode records and media are included in a final hashed inventory and ZIP. Setup, missing inputs and individual replay errors are caught so the archive cell can run before optional previews. Raw Dataset bytes remain read-only and are not copied. No checkpoint or training dependency is installed or loaded.

Local tests cover orientation sign/wrap, multi-field start checks, named qvel widths, all verdicts keeping training disabled, partial-error report export, source/controller parity and ZIP creation when setup/input is unavailable. Actual human replay and rendering are not claimed by those tests. Existing notebook 10 and its contributor-owned code are unchanged by this task.
