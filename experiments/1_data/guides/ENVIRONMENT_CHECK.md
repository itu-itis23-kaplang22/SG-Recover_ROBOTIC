# Cloud Dataset and simulator check

The user reports completing the first two notebooks and saving a private demonstration Dataset. Its cloud outputs have not yet been independently inspected.

1. Import `experiments/1_data/notebooks/02_environment_check.ipynb` into a private CPU notebook.
2. Enable Internet and attach exactly one prepared Dataset version.
3. Save and execute the complete version.
4. Verify both Dataset hashes, 160/40 nonoverlapping trajectory splits, and both simulator tasks.
5. Retain the complete small result directory under `sg-recover-environment`.

The notebook discovers the Dataset through its preparation manifest instead of assuming an account-specific mount name. It reads input files directly without copying demonstrations. The isolated virtual environment avoids changing the notebook kernel's training packages. Simulator subprocess logs survive most native rendering failures.

Expected success: `summary.json` reports `passed`, Can and Square each complete 100 steps, both camera streams produce images, and pose drift stays below 1 cm. This does not establish manipulation success or equivalence with the legacy training stack. Review failures before continuing.

Next work: verify observation and absolute-action adapters, establish legacy compatibility, then implement and measure a short single-GPU training/checkpoint-resume pilot. Long training follows a successful pilot.

## Python bootstrap correction

The first cloud attempt failed inside the host Python 3.13 `venv`/`ensurepip` bootstrap, before simulator package installation. The traceback alone does not identify the underlying ensurepip error. The original host-interpreter assumption was insufficient: the pinned NumPy 1.26.4 environment was validated on Python 3.12.

The corrected installation cell uses uv 0.9.18 to obtain Python 3.12.3 and seed pip independently of the host ensurepip. It creates a distinct environment outside the saved report directory, records setup logs and checks the interpreter version. An existing partial environment is preserved and never treated as usable merely because its Python executable exists. Dataset preparation does not need to be repeated for this failure. The corrected bootstrap has not yet been run on Kaggle.
