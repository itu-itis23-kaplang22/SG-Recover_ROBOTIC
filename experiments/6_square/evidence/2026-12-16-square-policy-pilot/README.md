# Completed Square pilot and image-convention diagnosis

Run `20261216T192406079157Z`. The owner supplied the 91-file report, approximately 1.15 MB compressed. Original archive and file digests are preserved; any published log filtering is recorded in `inventory.json`. Both preflight pose holds passed, and all three Square episodes completed without runtime errors.

| Seed | Success | Control steps | Plans | Inference time (s) | Episode wall time (s) |
|---|---|---:|---:|---:|---:|
| 21001 | No | 400 | 50 | 270.91 | 362.40 |
| 21002 | No | 400 | 50 | 273.61 | 357.67 |
| 21003 | No | 400 | 50 | 272.73 | 356.17 |

Observed task success was 0/3, with descriptive Wilson interval [0, 0.5615]. Each episode has 400 per-step records and 50 complete predicted chunks. Source/runner hashes and the recorded loaded Square policy identity agree with the supplied training artifact records. Actual weight bytes remain external. OpenGL reports Mesa llvmpipe software rendering; policy inference used CUDA. Rendering and inference must not be described as the same device workload.

The 20.05 s, 168x84, 20 fps silent video was inspected with sparse samples throughout. It shows motion toward the right-side object area, repeated movement/reorientation, and no completed placement. Video playback follows simulated 20 Hz time, not the roughly six-minute wall time per episode. Step records show mean target-position tracking errors approximately 3.85–4.72 cm and gripper commands sometimes outside [-1,1]; these observations alone do not establish the failure cause.

## Confirmed input-convention defect

The archived pilot's ObservationHistory passed raw OpenGL image rows directly to the model. However, [robomimic 0.2.0 EnvRobosuite.get_observation](https://github.com/ARISE-Initiative/robomimic/blob/v0.2.0/robomimic/envs/env_robosuite.py) reverses RGB rows even when extracting unprocessed dataset observations. [Robosuite 1.5.1 macros](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/macros.py) default to OpenGL, and its camera sensors apply the selected convention. Thus live model inputs were vertically inverted relative to the stored training images.

![Image-convention diagnosis](image-convention-diagnosis.png)

The saved old display helper flipped both live frames and already-oriented HDF5 frames for viewing; it did not fix inference. Here the original input orientations were reconstructed from those helpers' known transformations. The training frame is from a different demonstration/reset, so the comparison is not an identical-state reconstruction or an image-parity proof. Fixed scene landmarks and source behavior support the orientation finding.

In `orientation-comparison.csv`, raw agentview mean absolute pixel difference from the reference is approximately 71–72 intensity units, versus 22–23 after vertical correction. Wrist values decrease from approximately 79–82 to 11–12. These are diagnostic differences between distinct reset instances, not policy quality metrics.

## Correction and next gate

The renderer convention is now explicitly pinned to OpenGL before environment construction. ObservationHistory reverses rows once before CHW conversion to match the stored OpenCV-oriented RGB. It can also accept already-OpenCV observations without a second flip. HDF5 training preprocessing and trained weights are unchanged; reference figures no longer apply a spurious display flip. A row-marker regression checks exact source-wrapper equivalence and the no-double-flip case.

The new [camera-alignment pilot](../../../2_can_policy/notebooks/06_camera_alignment_pilot.ipynb) runs seed 21001 once per task with unchanged weights, action conversion, inference steps and 400-step budget. It tests the corrected interface before spending compute on longer training. A corrected live run has not yet executed, and orientation is not proven to be the sole cause of all failures. Other scene/controller differences and policy undertraining remain possible.

The original 0/3 observations remain valid measurements of the old deployed pipeline, not an estimate of the correctly preprocessed policy's capability. Do not silently combine old-interface and corrected-interface trials as one homogeneous benchmark.
