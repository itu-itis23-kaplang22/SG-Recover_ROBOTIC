# Decision 0002: A separate modern simulator compatibility stage

Date: December 15, 2026. Status: modern smoke check verified; legacy compatibility pending.

## Findings

Ubuntu-24.04 WSL exposed Python 3.12.3 and the NVIDIA GPU. The first venv failed because ensurepip was unavailable. Installation evidence is under `experiments/1_data/evidence/2026-12-15-simulator-setup`.

## Decision

Test modern robosuite/MuJoCo in an isolated environment for the initial physics/camera check. Because venv creation on `/mnt/c` was slow, use `~/.local/share/sg-recover/venv-sim` on ext4 while retaining logs from the stopped attempt. Pin requested packages in `environments/simulator-linux.txt` and record the resolved list.

OSMesa was tried first and crashed in native code; EGL subsequently passed. See [Decision 0003](0003-rendering-and-pose-frames.md).

This is not a reproduction of the legacy FAIL-Detect stack. Verify dataset scene metadata, absolute actions, preprocessing and policy/score outputs before mixing results. If a modern port is unsuitable, return to a separate legacy-compatible environment and update the decision.

## Acceptance criterion

Produce 84x84 agentview/wrist images and advance 100 absolute-pose control steps in both tasks with finite state. The later frame fix tightened the pose-hold acceptance threshold to 1 cm. Learned-policy task completion is outside this setup check.
