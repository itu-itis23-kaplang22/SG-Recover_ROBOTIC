# SG-Recover: Score-Guided Recovery for Generative Robot Policies

**Büşra Şahin** and **Gonca Kaplan**, YZV406E Robotics, Istanbul Technical University, Fall 2026

A robot that learned from demonstrations can notice that something went wrong, but then it usually just stops. SG-Recover lets it try again: after an alarm, only the arm moves back to an earlier pose that looked normal, the policy proposes eight new actions, and a learned score chooses one. No failure data is needed and the policy is never retrained.

![Before and after: the same start and the same gripper fault. On the left the robot fails, on the right it recovers.](assets/demo.gif)

*Same start, same gripper fault. Left: the arm goes back with a closed, empty gripper and fails. Right: the empty gripper opens on the way back, and the second try succeeds. ([Video](assets/demo.mp4))*

## What we found

We compared seven methods on the same 40 starts in five conditions, 1,400 simulated episodes of the robomimic Can task.

![Number of successes of 40 starts for each method and condition](assets/results.png)

- Choosing with the score did not help. SG-Recover was not better than picking one of the same eight actions at random, or than simply trying again. All 12 planned tests have an adjusted p of 1.0.
- Trying again seems to help when the can moves. Blind retry succeeded 23 times and the policy alone 18 times (5 starts won, 0 lost, p = 0.063).
- The alarm does harm when only the camera moves. The scene looks unusual, although the policy can often still do the task: 22 successes without recovery and 7 with SG-Recover.
- Recovery often got no real second try. When the arm went back with a closed, empty gripper, the alarm stayed on in 578 of 578 cases. In a small follow-up on 15 starts, opening the empty gripper raised success after a rewind from 15 of 84 to 36 of 88, for all methods alike.

These results come from one simulated task and 40 starts, so only large differences are visible. The follow-up is promising, but it is not proof. [Full results](experiments/5_comparison/results/README.md)

## How it works

```mermaid
flowchart LR
    A[Two cameras<br>and arm state] --> B{Alarm score above<br>the threshold?}
    B -- no --> C[Sample one<br>action chunk]
    B -- yes --> D[Move only the arm back<br>to a normal pose]
    D --> E[Sample eight chunks,<br>keep the lowest score]
    C --> F[Execute<br>eight steps]
    E --> F
    F --> A
```

| Part | What it does | Code |
|---|---|---|
| Policy | A flow-matching network turns noise into a 16-step action chunk; eight steps are executed | [fast_policy.py](src/sg_recover/fast_policy.py) |
| Alarm score (logpZO) | Is this *scene* unlike the demonstrations? | [scores.py](src/sg_recover/scores.py) |
| Alarm threshold | Conformal calibration on 200 successful runs, with at most 5% false alarms on average for new undisturbed successful runs | [calibration.py](src/sg_recover/calibration.py) |
| Rewind | Lifts the arm, moves it across and lowers it in 30 steps; the objects stay where they are | [rewind.py](src/sg_recover/rewind.py) |
| Selection score (RND) | Is this *action* unusual for the scene? | [ranking.py](src/sg_recover/ranking.py) |
| Recovery loop | Runs all seven methods with one 400-step budget and at most two rewinds | [engine.py](src/sg_recover/engine.py) |
| Gripper fix | Opens a closed gripper that holds nothing during the rewind | [gripper_release.py](src/sg_recover/gripper_release.py) |

One recorded recovery (start 56003): the can is moved, the arm misses it, the alarm starts, the arm goes back, and the second try succeeds. The policy alone failed on this start.

![Frames of a recovery](assets/example-recovery.png)

![Alarm score and threshold during this episode](assets/example-trace.png)

### The seven methods

| Method | Goes back | Candidates | After the alarm |
|---|---|---|---|
| Policy only | no | 1 | ignores the alarm |
| Detect and stop | no | 1 | stops |
| Blind retry | yes | 1 | tries again |
| Random-K | yes | 8 | picks one at random |
| **SG-Recover** | yes | 8 | picks the lowest score |
| Failure-aware | yes | 8 | also avoids actions like those that just failed |
| Early abort | yes | 8 | gives up if the alarm stays on |

Random-K and SG-Recover differ only in how they choose, so this pair shows the effect of the score alone.

### The five conditions

![Example frame of each condition](assets/conditions.png)

From left: no change; the can is moved 4 cm before the grasp; the can starts 4 cm away from its usual place; the gripper is forced open while it holds the can; the fixed camera is 10 cm higher.

## Experiments

Each folder has a short README with the question, the result, the notebooks and the recorded evidence.

| Folder | Question | Result |
|---|---|---|
| [1_data](experiments/1_data/README.md) | Are the data and the simulator usable? | Yes: 200 demonstrations per task, split 160/40; simulator checks passed |
| [2_can_policy](experiments/2_can_policy/README.md) | Can a policy learn the Can task? | From 0/3 to 85% (200 of 235 runs) |
| [3_scores](experiments/3_scores/README.md) | Do the alarm and the selection score work? | The alarm works well; the selection score is only slightly better than chance |
| [4_rewind](experiments/4_rewind/README.md) | Can the arm go back without resetting the scene? | Yes, and all parts work together |
| [5_comparison](experiments/5_comparison/README.md) | Does score-guided recovery help? | No benefit from the score; the gripper fix looks promising |
| [6_square](experiments/6_square/README.md) | Does the approach carry over to a second task? | Policy (78%), scores and alarm are ready; recovery was not compared |

## Run it

The tests and the result tables run on a normal computer with Python 3.10 or newer:

```bash
git clone https://github.com/itu-itis23-kaplang22/SG-Recover_ROBOTIC.git
cd SG-Recover_ROBOTIC
python -m pip install -e ".[data,training-data,reporting]"
python -m unittest discover -s tests                          # tests that need PyTorch are skipped without it
python experiments/5_comparison/analysis/summarize.py         # rebuilds the result tables
```

The experiments need a GPU and were run on Kaggle and Google Colab. The notebooks contain all the code they need. To repeat the main result, run them in this order and attach the outputs of the earlier ones:

1. [01_prepare_dataset](experiments/1_data/notebooks/01_prepare_dataset.ipynb) downloads and checks the demonstrations.
2. [04_train_image_policy](experiments/2_can_policy/notebooks/04_train_image_policy.ipynb), [08_can_continue_compare](experiments/2_can_policy/notebooks/08_can_continue_compare.ipynb) and [10_train_can_fast](experiments/2_can_policy/notebooks/10_train_can_fast.ipynb) train the policy.
3. [09_fit_score_models](experiments/3_scores/notebooks/09_fit_score_models.ipynb) and [13_calibrate_can_alarm](experiments/3_scores/notebooks/13_calibrate_can_alarm.ipynb) fit the scores and the alarm.
4. [20_can_corrected_disturbances](experiments/5_comparison/notebooks/20_can_corrected_disturbances.ipynb) runs the comparison (`MODE='main'`) and the gripper follow-up (`MODE='followup'`).

Trained weights are too large for Git and stay in the saved Kaggle outputs. Their SHA-256 fingerprints are in the experiment folders.

## Repository layout

| Path | Contents |
|---|---|
| `src/sg_recover/` | The Python package |
| `experiments/` | Notebooks, guides, results and evidence, grouped by experiment |
| `scripts/` | Programs that the notebooks run, and `notebook_builders/`, which generates the notebooks |
| `tests/` | Automatic tests |
| `configs/`, `environments/` | Experiment protocol and package versions |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [design decisions](docs/README.md), proposal and project history |
| `assets/` | Images and the demo video |

## Built on

[FAIL-Detect](https://github.com/CXU-TRI/FAIL-Detect) provides the policy architecture and the two scores. The demonstrations come from [robomimic](https://robomimic.github.io/), and the tasks run in [robosuite](https://robosuite.ai/) on [MuJoCo](https://mujoco.org/). The rewind, the selection after an alarm, the comparison and the disturbances are our own work.
