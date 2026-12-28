# Streaming training inputs

`src/sg_recover/training_data.py` reads the fixed trajectory partitions directly from read-only HDF5 files. It opens files per sample rather than retaining handles across workers and loads only the requested images. A full image replay buffer is not required.

## Representation and timing

- Raw absolute actions: xyz, axis-angle, gripper (7 dimensions).
- Policy actions: xyz, first two rotation-matrix rows flattened in row order, gripper (10 dimensions). This matches the PyTorch3D 6D convention used upstream.
- Horizon 16; observation steps 2; endpoint padding 1 before and 7 after.
- A trajectory of length L contributes L-7 windows, starting from -1 through L-9 inclusive. Windows never cross trajectories.
- Execute the unnormalized prediction slice `[1:9]`, converting rotations back to axis-angle for eight 7D controller actions.
- Stored uint8 THWC images become float32 TCHW /255. No display-only vertical flip is applied. Subsequent image normalization maps [0,1] to [-1,1].

The decoder projects nondegenerate 6D rows onto SO(3) with Gram-Schmidt. Zero or collinear rows are rejected. Rotation roundtrip checks compare physical rotations, since equivalent axis-angle vectors need not have identical coordinates.

## Normalization and partition protection

Fit statistics use only fit trajectories, without padding. Absolute-action position, end-effector position and gripper qpos use range scaling; constant dimensions map to zero. Action rotation/gripper and observation quaternion use identity transforms, following the non-legacy upstream absolute-action rules. Validation can fall outside the fit range; no clipping or refitting is performed.

The official dataset implementation computes statistics over the complete replay buffer. Our fit-only scan deliberately prevents leakage. References at FAIL-Detect revision `b758e55f7c0c988188f2e4876ffc03ae8a3c30ed`: `common/sampler.py`, `dataset/robomimic_replay_image_dataset.py`, `model/common/rotation_transformer.py`, `common/normalize_util.py`, and `policy/flow_unet_hybrid_image_policy.py`, under `diffusion_policy`.

## Cloud audit

Run [03_training_input_check.ipynb](../notebooks/03_training_input_check.ipynb) on CPU with exactly one prepared Dataset attached. It checks rotation roundtrips over all actions, fits normalizers from fit trajectories only, and inspects boundary/middle windows in both partitions. Reports include split digests, source digest records, versions and source environment metadata. Full-file digests are not recomputed; notebook 02 checked them against the preparation manifest.

This audit does not compare trained policy predictions or establish scene equivalence. Full encoder/flow-network GPU initialization, finite optimizer updates, checkpoint-resume equivalence and live policy execution remain pending. No trained manipulation policy is claimed.
