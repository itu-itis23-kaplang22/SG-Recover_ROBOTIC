# Proposed workflow: GitHub + Kaggle

Date: December 15, 2026. Status: proposal; account-specific GPU/quota and cloud execution are not verified.

## Storage responsibilities

The local C: drive had approximately 6 GB free, while the two required demonstration files alone need 4.61 GB. Moving data and training to Kaggle reduces this local bottleneck.

| Location | Artifacts |
|---|---|
| GitHub | Code, notebook sources, config, seeds/splits, documentation and small reports |
| Private Kaggle Dataset | Can/Square demonstrations and their source/hash/split manifests |
| Saved notebook outputs | Model/optimizer/EMA checkpoints, logs and run manifests |
| Local computer | Development, core checks, simulator debugging and small report copies |

Use attached `/kaggle/input` data rather than repeatedly copying it into `/kaggle/working`.

## Concrete first steps

1. Create a private Kaggle notebook with GPU disabled and Internet enabled.
2. Import [00_kaggle_preflight.ipynb](../../experiments/1_data/notebooks/00_kaggle_preflight.ipynb) and run all cells.
3. Check the runtime/package report and bounded official ZIP metadata result. This notebook does not install the training stack or download demonstrations.
4. Save the notebook/output version. Inspect any missing packages and prepare a separate simulator/model compatibility pilot.
5. Use [01_prepare_dataset.ipynb](../../experiments/1_data/notebooks/01_prepare_dataset.ipynb) to stream only the two PH absolute-action files, audit HDF5/integrity and generate split lists. This CPU data preparation can proceed independently; simulator/model compatibility must pass before training. Create a private versioned Dataset from the saved output.
6. Attach that exact Dataset version to a short Can GPU pilot. Measure memory, training time, checkpoint size and resume correctness using a small batch and few optimizer steps.
7. If the pilot passes, train the Can policy and then fit-only logpZO/RND. Repeat the validated workflow for Square with distinct run/config IDs.
8. Keep calibration and main evaluation separate. Choose their execution platform from measured throughput and remaining quota.

The notebook supplied here is a runtime/metadata preflight, not a full training notebook. No Kaggle account changes, Dataset creation, simulator cloud test or training run have been performed.

## Resumable training

- Save model, optimizer, EMA, epoch/global step, normalizer, source/data/split/config IDs, RNG and any scheduler/AMP scaler state.
- Save on optimizer-step boundaries; do not assume partial gradient accumulation can be resumed from weights alone.
- Add the previous saved output version as the next session's input and test restart correctness in the pilot.
- Record the notebook/container version and actual device for every run.
- Verify files in a saved notebook/output version; merely writing into a running session is not a durable backup guarantee.
- Retain complete small logs and milestone states. Avoid creating a large checkpoint for every epoch; keep the last and best states plus explicitly versioned research milestones.

## Platform constraints

[Notebook documentation](https://www.kaggle.com/docs/notebooks) lists a 12-hour CPU/GPU session limit and 20 GB of saved notebook outputs. [GPU guidance](https://www.kaggle.com/docs/efficient-gpu-usage) describes a typical 30-hour weekly quota that can vary with resources. Verify the actual accelerator and remaining quota in the user's account.

[Dataset documentation](https://www.kaggle.com/docs/datasets) distinguishes versioned Datasets from notebook outputs and supports private data sources. Do not confuse dataset storage, output space and GPU quota.

The first goal is a passing compatibility/pilot check, not a promised total training time. Two available GPUs do not automatically combine their VRAM; validate one GPU first.
