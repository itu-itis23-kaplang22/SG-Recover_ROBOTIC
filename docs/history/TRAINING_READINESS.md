# Progress and training readiness

## Update: December 16, 2026

The real training-input cloud audit passed and is retained in [the input report](../../experiments/1_data/evidence/2026-12-16-kaggle-training-inputs/README.md). The [combined GPU notebook](../../experiments/2_can_policy/notebooks/04_train_image_policy.ipynb) instantiated the full policy and reached optimization on Tesla T4, but its continuation gate failed after checkpoint reload. The device-placement correction is prepared; successful continuation, full-stage training and Square optimization remain pending. See [the attempt report](../../experiments/2_can_policy/evidence/2026-12-16-kaggle-training-attempt-01/README.md) and [workflow limits](../../experiments/2_can_policy/guides/IMAGE_POLICY_TRAINING.md).

The demonstration Dataset has been prepared on Kaggle. The saved environment-check archive was inspected: file digests match preparation records, the 160/40 trajectory splits passed, and both modern simulator tasks passed 100 steps. Evidence is in [the cloud report](../../experiments/1_data/evidence/2026-12-16-kaggle-environment-check/README.md).

The streaming inputs and fit-only normalizer are ready for [notebook 03](../../experiments/1_data/notebooks/03_training_input_check.ipynb). Seven new offline tests pass; the real-data input audit and full image-policy GPU integration are pending. No model has been trained. The original December 15 assessment below is historical and does not describe current Dataset availability.

## Overall progress

Approximately **20%**, estimated from scope rather than file/test counts. Planning, the initial recovery core and environment checks are complete. Real model/data integration, training, calibration, paired evaluation and final analysis remain the larger portion of the project.

| Area | Status |
|---|---|
| Roadmap, protocol and records | Initial version ready; protocol not locked |
| Seven-method core | Synthetic validation only; real models not connected |
| Modern Can/Square simulator | Two cameras and 100 pose-hold steps/task passed |
| Legacy-data/modern-scene equivalence | Pending |
| Demonstrations | Official archive metadata inspected; contents not downloaded |
| CUDA training stack | Torch absent from the inspected simulator environment |
| Policy/logpZO/RND training | Not started |
| Calibration and main experiments | Not started |
| Final result-based report/slides | Not started |

## Available resources

- RTX 4070 Laptop GPU with approximately 8 GB VRAM, visible in WSL.
- Working Python 3.12 / robosuite 1.5.1 / MuJoCo 3.3.7 simulator environment.
- Verified rendering used EGL + CPU Mesa llvmpipe, not CUDA training.
- Approximately 6.17 GB free on C: at inspection; no other local filesystem drive was found.

## Actual dataset sizes

The [official Diffusion Policy training directory](https://diffusion-policy.cs.columbia.edu/data/training/) is linked by the [official source README](https://github.com/real-stanford/diffusion_policy#-reproducing-simulation-benchmark-results). Its image ZIP is 84,754,919,326 bytes. Downloading the entire archive is unnecessary.

Only **3,998 bytes** of central-directory metadata were transferred. This does not verify HDF5 content or SHA-256.

| Required PH absolute-action file | Uncompressed bytes | Compressed member bytes |
|---|---:|---:|
| `can/ph/image_abs.hdf5` | 2,010,694,944 | 575,876,716 |
| `square/ph/image_abs.hdf5` | 2,603,429,840 | 490,572,463 |
| Total | **4.61 GB** | **1.07 GB** |

The raw index is in `docs/history/validation/2026-12-15-training-readiness/official-archive-index.json`. The duplicate relative-action files and other tasks are not needed.

The available local disk budget is insufficient once CUDA/PyTorch, processed caches, temporary files and optimizer/EMA checkpoints are included. Choose adequate storage before a large download. The proposed cloud solution is [Kaggle](KAGGLE_PLAN.md); no cloud training has started.

## Training prerequisites and order

1. Select storage for data/cache/checkpoints and measure the required budget.
2. Download the two PH files; verify SHA-256, trajectory count, success evidence, images, action representation and simulator metadata.
3. Split 200 successful demonstrations/task into 160 fit and 40 validation trajectories. Keep every window from a trajectory in one partition and save its IDs.
4. Build a CUDA-enabled PyTorch environment compatible with the policy/score code. Simulator setup does not prove training-stack compatibility.
5. Numerically verify body/site frames, absolute-action conversion, image order, normalization and `[1:9]` execution against the official policy/score behavior.
6. Run a short real forward/backward/optimizer pilot. Measure peak VRAM, step time, checkpoint bytes and resume correctness before selecting batch/accumulation settings. The official network has not been shown to fit 8 GB VRAM.
7. Train the policy, then freeze its encoder and export fit-only demonstration features to train logpZO and RND. Do not use validation demonstrations for score fitting.
8. Collect 200 fresh successful calibration rollouts/task: 100 for band shape and 100 for the quantile, separate from demonstrations and evaluation seeds.
9. Run the throughput pilot, lock the protocol and execute paired main evaluation.

## Time and artifact requirements

No measured GPU training time is available yet. Upstream defaults include batch 64 and 800 epochs; feasibility must be measured. Estimate runtime and total storage from the pilot. Low training loss alone does not establish manipulation success.

Checkpoint metadata includes source/data/split/config hashes, seed, normalizer, epoch/global step, model, optimizer, EMA and relevant RNG/scheduler/scaler state. Keep large weights in a recorded artifact store while committing their provenance and hashes.
