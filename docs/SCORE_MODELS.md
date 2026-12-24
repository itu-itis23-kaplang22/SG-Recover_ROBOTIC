# logpZO and RND score models

SG-Recover uses two frozen scores learned from successful demonstrations only (proposal, Section IV-A):

| Score | Input | Role in SG-Recover | Engine method |
|---|---|---|---|
| **logpZO** | Observation features `O_t` | Alarm, compared with the conformal band; checkpoint eligibility (`score <= band mean`) | `Models.detect` |
| **RND** | Observation features and a 16-step normalized action chunk | Ranks the K candidate chunks after a rewind | `Models.score` |

Implementation: [`src/sg_recover/scores.py`](../src/sg_recover/scores.py). Fitting: [`scripts/train_score_models.py`](../scripts/train_score_models.py) through [notebook 09](../notebooks/09_fit_score_models.ipynb). Tests: [`tests/test_scores.py`](../tests/test_scores.py).

## Source and inputs

The networks and losses are ported from FAIL-Detect commit `b758e55f7c0c988188f2e4876ffc03ae8a3c30ed`, the same pin as the policy: `UQ_baselines/logpZO/train.py`, `UQ_baselines/RND/{net,train}.py`, `UQ_baselines/CFM/net_CFM.py` and the score functions in `UQ_test/eval_load_baseline.py`. Both use the upstream `ConditionalUnet1D` with `down_dims=[256, 512, 1024]`, kernel 5 and 8 groups. That is 62.1M parameters for logpZO, plus 66.9M each for the RND predictor and its frozen random target.

Inputs match upstream `save_data.py`:
- `O_t` is the policy's `global_cond`: its observation encoder applied to the two most recent normalized observations, then flattened (2 × 137 = 274 values for Can/Square). It is computed in fp32 with the policy in eval mode, so the random crop is replaced by the deterministic center crop.
- Actions are the full 16-step chunk in the policy's **normalized** 10-D action space (xyz, 6-D rotation, gripper), the same coordinates `Models.sample` returns.

## Definitions as implemented

- **logpZO.** Zero-pad `O_t` into rows of 10 values, with the row count rounded up to a multiple of 4 (274 → 28 × 10). Train a flow-matching velocity field from the observations to N(0, I) (`x_t = x_0 + t (x_1 - x_0)`, integer time `100 t`). Score: `||O + v(O, 0)||²`.
- **RND.** A frozen random U-Net target and a trained predictor, both conditioned on `O_t`. The score is the **sum over the 16 action steps of the per-step L2 distance** between their outputs. This is the upstream reduction (`PairwiseDistance(p=2)` and then `.sum(dim=1)`), not the squared norm in the proposal's equation. The training loss is the mean per-step distance.

## Fitting protocol

- **Data.** Only the 160 fit trajectories per task (Can 17,470 windows, Square 22,974). Validation windows (4,337 / 5,780) are never used for updates; they give held-out losses and scores.
- **Settings.** Upstream values: Adam, learning rate 1e-4, batch 128, 200 epochs. The seed 1103 is also used to initialize the RND target. fp16 autocast is the one change; see [decision 0004](decisions/0004-score-model-fitting.md).
- **Policy identity.** The saved bundle `score-models.pt` records the frozen policy checkpoint's SHA-256. `load_bundle` refuses any other policy, because the scores depend on that policy's encoder. **Fit scores only after the final policy for a task is chosen.** For Can this is the step-10,300 policy from notebook 10 (17 of 20 fresh live starts); notebook 09 selects it by SHA-256.
- **Policy settings.** The bundle also records how the policy was tested live: sampler steps, fp16 sampling and scene look. Fitting itself never samples actions, so these do not change the fitted scores. They matter when candidates are sampled, during calibration and recovery.

## Diagnostics produced

For each task: per-epoch fit and validation losses, score summaries for fit, validation and control inputs, and AUROCs:

| Check | Meaning | Hoped for |
|---|---|---|
| validation vs fit | Do held-out successful demonstrations score like training ones? | ≈ 0.5 (high values would mean false alarms on normal behaviour) |
| logpZO: shuffled features vs validation | Each feature column permuted independently: same marginals, broken joint structure | ≈ 1 |
| RND: mismatched pairs vs validation | Each action chunk scored with another window's observation | ≈ 1 |

These are sanity checks on the fitted functions. They are **not** failure-detection accuracy, which needs live rollouts labeled success/failure and calibrated alarms.

## Can results (December 24)

Kaggle SG-09 version 1 (run `20261224T112205897370Z`) fitted both scores on the step-10,300 Can policy in 2 h 10 min on one T4: 47 min for logpZO and 80 min for RND.

| Check | AUROC |
|---|---|
| logpZO: validation vs fit | 0.632 |
| logpZO: shuffled features vs validation | 1.000 |
| RND: validation vs fit | **0.998** |
| RND: mismatched pairs vs validation | 0.961 |

| Median score | Fit | Validation | Control |
|---|---|---|---|
| logpZO | 50.5 | 56.1 | 463.7 (shuffled) |
| RND | 0.168 | 0.485 | 2.820 (mismatched) |

- **logpZO behaves as intended.** Held-out demonstrations score slightly higher than fit ones, far below the control. Its final losses match (0.0366 fit, 0.0368 validation).
- **RND memorised part of the fit data.** Its fit loss kept falling (0.0103) while its validation loss levelled off near 0.036 from about epoch 100. The validation loss did not rise again, so these numbers do not show that longer training harmed held-out scores.
- **Do not take an RND threshold from the fit windows.** Nearly every new observation would exceed it.
- **RND's ranking is not yet tested.** SG-Recover compares candidates for the *same* observation, and the mismatched-pair check does not measure that. Before recovery runs, test on held-out windows whether RND prefers the demonstrated action over other actions for the same observation, including candidates sampled from the policy.

The weights stay in the SG-09 saved output: `artifacts/can/score-models.pt`, SHA-256 `25aa9df3f3070187b6bf09ce6a448f8f2fe0cad6f20a2f925a65c67e26802b30`.

## Using the fitted scores

```python
from sg_recover.scores import FrozenScoreModels
models, identity = FrozenScoreModels.from_bundle(path, policy, policy_checkpoint_sha256)  # engine.Models
look = identity['policy_settings']['demonstration_look']  # build the live scene with demonstration_look(look)
```

`observation` is the policy input dict (1 × 2 × … tensors on the policy device) from the live environment adapter. `sample` seeds torch from the episode's NumPy RNG and uses the same sampler and number of steps as the policy's live tests (`fast_policy.sample_actions`). The number of steps has no default. `detect` and `score` reuse one fp32 encoding of the same observation object.

## Remaining work

1. Test RND's ranking for a fixed observation (see the Can results), and import the SG-09 report. Fit Square once it has a final policy.
2. Collect successful calibration rollouts with the frozen policy, record the logpZO curve per rollout, and fit the band with `calibration.fit_band`. The variable-length alignment in `configs/protocol.json` is still unresolved.
3. Connect `FrozenScoreModels` to the live robot-only rewind environment adapter, then measure detector TPR/TNR on unmodified rollouts.
