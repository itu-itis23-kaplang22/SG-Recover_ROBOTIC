# Appearance comparison interrupted by renderer device selection

Run `20261223T211713469907Z`: current appearance completed (human controls 3/3, learned policy 0/3). Recorded appearance failed before any control or policy episode: CUDA worker 1 was mapped to EGL device 1 although the available renderer exposed only device 0. The paired result is incomplete; no appearance-effect conclusion can be drawn.

All 313 inventory entries were verified and originals retained unchanged. The corrected worker explicitly sets both the robosuite render device and MUJOCO_EGL_DEVICE_ID to 0, independently of CUDA visibility. A regression check covers CUDA_VISIBLE_DEVICES=1. The corrected cloud run remains pending.

The proposed step-10,300 Can checkpoint is SHA-256 `2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd`. The collaborator reports 17/20 fresh confirmation successes for the recorded appearance with 20 sampler steps; raw SG-10 evidence has not been independently imported here. Fixing appearance comparison does not replace that confirmation or train another model. The current notebook still pins the old checkpoint for its controlled 100-step FP32 comparison; it does not silently substitute the new checkpoint.
