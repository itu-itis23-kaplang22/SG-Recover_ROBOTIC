# Decision 0003: EGL rendering and grip-site pose conventions

Date: December 15, 2026. Status: verified for 100 control steps in both tasks.

## Observations

1. Task constructors rejected the `seed` keyword even though the base MujocoEnv supports it. Seed NumPy, Python random and env.rng explicitly before reset.
2. OSMesa terminated with native SIGSEGV. The exact native cause remains unresolved; the 19 Linux core tests passed independently.
3. EGL completed two-camera, 100-step runs for both tasks.
4. The initial EGL hold test drifted approximately 9.1 cm when using the body quaternion as a site-orientation target. This was not sufficient for precise control.

## Frame finding

`robosuite/robots/robot.py` in 1.5.1 explains that legacy `eef_quat` reports the end-effector body orientation, while `eef_pos` reports the grip-site position. `eef_quat_site` provides the corresponding site orientation.

An absolute OSC target must combine position and orientation from the same site frame. The smoke check was corrected to use `robot0_eef_quat_site`, and the earlier diagnostic run was retained.

## Decision

- Default this machine's smoke check to EGL.
- Use grip-site poses for absolute commands and rewind checkpoints.
- Tighten hold acceptance from 10 cm to 1 cm; both corrected runs passed.
- Query actual OpenGL vendor/renderer/version. The verified renderer was Mesa llvmpipe, not NVIDIA GPU rendering.
- Preserve a source snapshot for future simulator runs.

Full metrics and failed attempts are in `experiments/1_data/evidence/2026-12-15-simulator-validation`. These ideal fixed-target checks do not imply real-robot precision or recovery-policy success.

## Effect on learned models

Do not silently change legacy policy proprioception. If a policy was trained on body-frame `eef_quat`, preserve that observation contract. Controller/rewind pose and policy observations require separate verified conversions in the adapter.
