# 1. Data and simulator

Are the demonstrations and the simulator usable for training and testing? Yes. We use the *proficient human* demonstrations of robomimic. Every demonstration is successful.

| | Can | Square |
|---|---:|---:|
| Demonstrations | 200 | 200 |
| Fit / validation split | 160 / 40 | 160 / 40 |
| Training windows of 16 steps | 17,470 | 22,974 |
| Validation windows | 4,337 | 5,780 |

The robot sees two 84x84 cameras, the hand pose and the finger positions, for the last two time steps. An action has 10 numbers: position (3), rotation (6) and gripper (1). The control rate is 20 Hz. The split is made by demonstration and not by window, so similar windows never end up on both sides.

The simulator check first failed, because the orientation target was given for the hand body instead of the grip site. With the correct frame, the arm held its pose within 1 cm for both tasks.

| Notebook | Purpose |
|---|---|
| [00_kaggle_preflight](notebooks/00_kaggle_preflight.ipynb) | Check the Kaggle machine |
| [01_prepare_dataset](notebooks/01_prepare_dataset.ipynb) | Download, check and split the demonstrations |
| [02_environment_check](notebooks/02_environment_check.ipynb) | Check physics, cameras and control |
| [03_training_input_check](notebooks/03_training_input_check.ipynb) | Check windows, actions and scaling |

Guides: [data preparation](guides/DATA_PREPARATION.md), [training inputs](guides/TRAINING_INPUTS.md), [simulator setup](guides/SIMULATOR_SETUP.md), [environment check](guides/ENVIRONMENT_CHECK.md). Recorded runs are in [evidence](evidence).
