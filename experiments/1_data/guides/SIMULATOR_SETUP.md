# Linux / WSL simulator setup

## Scope

This modern robosuite/MuJoCo environment checks Can/Square physics, cameras and absolute OSC control. It is not yet a verified legacy FAIL-Detect checkpoint/data environment. See [Decision 0002](../../../docs/decisions/0002-simulator-compatibility.md).

The official [robosuite installation guide](https://robosuite.ai/docs/installation.html) describes Linux/macOS and isolated environments. This project used the existing Ubuntu-24.04 WSL distribution; the Windows core-test environment remains separate.

## System dependencies

- Ubuntu 24.04 / Python 3.12.
- `python3.12-venv`, `libosmesa6`, `libglfw3`, `build-essential`, `python3.12-dev`.
- Source/report storage in the project, with Python dependencies on the faster Linux filesystem.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv libosmesa6 libglfw3 build-essential python3.12-dev
```

Actual package-manager output is preserved under `experiments/1_data/evidence/2026-12-15-simulator-setup`.

## Python environment

From the project root in Linux:

```bash
python3 scripts/setup_simulator.py
```

The default target is `~/.local/share/sg-recover/venv-sim`; override it with `--environment`. A new report directory records commands, exit codes, logs, requirements hash, local-wheel hashes and resolved versions. The requested dependencies are in `environments/simulator-linux.txt`; the resolved list is in `environments/simulator-linux-resolved.txt`.

Creating a venv on WSL `/mnt/c` was slow. Dependencies were moved to ext4 while source/report files stayed in the Windows workspace. The recorded machine-specific path is `<home>/.local/share/sg-recover/venv-sim`; environments are not committed.

For slow package transfers, `scripts/fetch_wheel.py` uses official PyPI URL/size/SHA-256 metadata, bounded parallel ranges and a final full-file hash. The installer passes completed local wheels directly; `--find-links` alone did not prevent repeated index downloads. Metadata and failed attempts are preserved.

## Real physics/camera smoke check

Use a new output directory:

```bash
MUJOCO_GL=egl ~/.local/share/sg-recover/venv-sim/bin/python \
  scripts/simulator_smoke.py --output runs/simulator-check-001 --steps 100
```

The script creates `PickPlaceCan` and `NutAssemblySquare` with Panda and absolute world-frame OSC_POSE. It holds the initial grip-site pose. Both cameras must produce finite nonblank 84x84x3 frames, simulator state must remain finite, 100 steps must complete and maximum hold drift must remain below 1 cm.

The position and quaternion come from the same grip-site frame. The legacy body quaternion `eef_quat` is not used directly as an absolute site-orientation target. This does not change the frozen policy's training-observation convention.

Outputs include a manifest, report, executed source snapshot, per-task step logs and initial/final camera images. A trained policy is not used and task completion is not the acceptance criterion.

## Verified behavior and limitations

- EGL worked with Mesa llvmpipe software rendering. NVIDIA visibility in WSL does not establish GPU rendering or CUDA training.
- OSMesa terminated with SIGSEGV; its exact native cause is unresolved and its logs are retained.
- Images are flipped vertically for viewing only; policy preprocessing remains unverified.
- The smoke controller takes 7D xyz/axis-angle/gripper; the proposed policy uses 10D xyz/6D-rotation/gripper. Verify the conversion in the adapter.
- Legacy dataset scene metadata and the modern scene must be compared before evaluation.
- Failed runs remain separate from subsequent successful attempts.
