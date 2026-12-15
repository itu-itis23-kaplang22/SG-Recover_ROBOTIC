# Kaggle notebooks

## Start here

Import [00_kaggle_preflight.ipynb](00_kaggle_preflight.ipynb) into a new private Kaggle notebook. Start with GPU disabled and Internet enabled, then run all cells.

The notebook is standalone: no GitHub credentials, data attachment, package installation or local dataset upload is needed. It records the runtime, package versions, storage and bounded official archive metadata. CUDA being unavailable is expected with GPU disabled.

Save the notebook/output version. The printed output directory contains `runtime.json`, `archive-index.json` and `README.md`. Missing packages and errors determine the next setup step.

This is not a training notebook. No demonstrations, simulator checks or learned-policy runs are performed. Actual training requires verified adapters, dataset preparation, a pinned environment and a short GPU/resume pilot.

See [the full Kaggle plan](../docs/KAGGLE_PLAN.md) and [training readiness](../docs/TRAINING_READINESS.md).
