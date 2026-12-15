# Initial FAIL-Detect source audit

Source: https://github.com/CXU-TRI/FAIL-Detect

Downloaded revision verified with `git rev-parse HEAD`: `b758e55f7c0c988188f2e4876ffc03ae8a3c30ed`.

## Confirmed configuration

`diffusion_policy/configs_robomimic/image_{can,square}_ph_visual_flow_policy_cnn.yaml` specifies:

- Horizon 16, eight action steps and two observation steps.
- Absolute actions and 10D xyz/6D-rotation/gripper policy representation.
- `image_abs.hdf5`; a 400-control-step horizon for both tasks.
- Initial batch 64, 800 epochs and `cuda:0`. Local feasibility has not been measured.

In `flow_unet_hybrid_image_policy.py`, `predict_action` normalizes observations, encodes images and concatenates the two-step features as `global_cond`. `action_pred` is the unnormalized full prediction. Execution starts at `n_obs_steps - 1`, giving `[1:9]` here. The new core uses `action_start=1`; a real adapter must verify matching transformations.

## Score behavior

`UQ_test/eval_load_baseline.py` passes `action_pred` and `global_cond` to RND and reduces its output over time. logpZO pads/reshapes observation features into 10-channel sequences with lengths divisible by four, evaluates the network at time zero, adds its output to the observation and computes the squared norm.

RND's `PairwiseDistance` and reduction must be checked against the actual official output rather than assumed equivalent to a simplified squared-norm formula.

## Remaining compatibility work

- The official stack pins Python 3.9, Torch 1.12.1, CUDA 11.6 and older free-mujoco-py/robosuite. It is not the modern smoke environment.
- `UQ_test/timeseries_cp` contains FunctionalPredictor and the Tfunc modulation reference.
- The core's sample-std modulation has not been compared numerically with Tfunc; exact reproduction is not claimed.
- The default runner can create many parallel environments and videos. Begin with one environment and restricted output.
- Audit split-mask preservation in `save_data.py` and the feature-export workspace.
- No trained checkpoints or demonstration contents have been obtained yet.
- Modern physical/camera setup passed, but legacy observation/action and scene compatibility remain pending.

This audit records source findings, not a successful reproduction of the full research pipeline.
