# End-to-end project plan

Current execution is defined by the [finishing plan](docs/FINISHING_PLAN.md). Gonca owns the remaining work. The milestone ledger below distinguishes implemented components, contributor-reported results and actual integrated execution.

## Research objective

An alarm alone does not recover a failed manipulation. SG-Recover returns only the robot to an eligible pose and ranks fresh action chunks using frozen scores learned from successful demonstrations. It does not train a separate recovery controller.

The primary question is whether score-guided selection improves task success over blind retry and compute-matched random selection under identical retry and cumulative-step budgets. Secondary questions examine failed-attempt avoidance and the successes lost or retries saved by early abort.

**Scope checkpoint:** current integration and contributor configuration focus on Can. The contributor proposed deferring Square ([decision 0006](docs/decisions/0006-can-only-and-alarm-calibration.md)); owner agreement remains pending in that decision. The original proposal includes both tasks. Explicitly declare the delivery scope before main evaluation.

## Milestones and acceptance criteria

| Stage | Work | Acceptance criterion | Status |
|---|---|---|---|
| 1 | Requirements, repository and protocol | Seven methods, tasks, metrics and data splits documented | Initial version complete; protocol remains a draft |
| 2 | Recovery/calibration/ranking core | Behavioral tests pass; synthetic end-to-end run writes evidence | Initial version complete |
| 3 | Source pin and simulator/training environments | Both tasks render and run 100 control steps | Modern physics/cameras pass; legacy/training compatibility pending |
| 4 | Dataset preparation | 200 successful demonstrations/task, hashes, schema and 160/40 split | Data and input cloud audits passed; recorded evidence retained |
| 5 | Policy and score training | Configs, checkpoints, curves and held-out validation recorded | Initial training archived; selected Can step 10,300 and fitted scores contributor-reported; raw final evidence import pending |
| 6 | Real adapters and rewind | Physical motion and integrated learned-policy behavior validated | Physical component passed; real-policy adapter implemented; integrated pilot execution pending |
| 7 | Perturbations and band calibration | Fixed disturbances and 100+100 successful calibration rollouts/task | Can band contributor-reported; five disturbance components implemented/tested locally; real output, learned integration and protocol lock pending |
| 8 | Throughput pilot | Episodes/hour, VRAM and cost recorded on separate seeds | Pending |
| 9 | Lock experiment design | Disturbances, seeds, N and config hash frozen before main results | Pending |
| 10 | Paired main evaluation | Original two-task 7,000/3,500; Can-only 3,500/1,750 requires explicit scope decision | Pending |
| 11 | Analysis and ablations | Paired intervals, scope-dependent Holm family, detector and abort analyses | Pending main outcomes |
| 12 | Final deliverables | Data-backed English report, slides, videos and reproduction guide | Evidence-backed draft prepared; main result tables and final media pending |

## Environment and data

Use an isolated training stack and record all resolved versions. The modern WSL smoke environment is not yet equivalent to the legacy FAIL-Detect benchmark stack. The proposed cloud route is described in [Kaggle plan](docs/KAGGLE_PLAN.md).

For Can and Square, obtain the proficient-human absolute-action `image_abs.hdf5` files. Record source URL, bytes and SHA-256; verify trajectory count, success evidence, image keys/shapes, action representation and simulator metadata. A ZIP directory listing does not verify HDF5 content.

Split demonstration IDs once into 160 fit and 40 validation trajectories per task. Keep all windows from a trajectory in the same partition. Do not fit the score networks on validation trajectories. The policy's frozen encoder exports features from the fit set only.

Start from flow matching with H=16, eight executed actions, two observations and 84x84 images. Upstream defaults include batch 64 and 800 epochs. Measure memory and step time before selecting feasible batch/accumulation settings; do not assume these defaults fit local VRAM or a hosted GPU.

Every checkpoint records dataset/split/config hashes, source commit, seed, normalizer, epoch/global step, model, optimizer and EMA states. Keep external telemetry disabled by default; local logs are sufficient.

## Adapter and robot-control validation

- Match image ordering, preprocessing, feature construction and normalization to training.
- Match rotation conventions and the conversion from the policy's 10D xyz/6D-rotation/gripper output to the simulator's 7D xyz/axis-angle/gripper command.
- Execute `[1:9]`, not `[0:8]`, for the upstream two-observation policy.
- Compare RND inputs and reductions numerically against official functions.
- Use grip-site pose for absolute controller commands and rewind checkpoints. Preserve legacy body-quaternion policy observations if the policy was trained with them.
- Use lift, traverse and descent commands with workspace checks. Contact is part of the outcome; objects may move physically but must never be restored from a historical snapshot.
- Clear queued actions and rebuild fresh observation history after rewind. Any physical steps used for that refresh consume the shared budget.

## Perturbations and protocol lock

Evaluate nominal operation, a one-time object displacement, an out-of-training-range initial pose, a brief gripper opening and a persistent 10 cm upward agentview shift. Fix magnitudes, valid ranges, onset and duration during the pilot. A persistent camera shift is not an irrecoverability label.

Both tasks have a common 400-control-step cumulative budget. Initial recovery settings are at most two rewinds, checkpoint age of at least 16 task steps, K=8 candidates, five recovery replans and lambda=1. Rewind never replenishes the budget.

Use distinct demonstration, pilot, calibration and evaluation splits/seeds. Collecting 200 successful calibration rollouts may require more than 200 attempts; report that cost. Prespecify variable-length rollout alignment rather than filling unknown tails arbitrarily.

After the pilot choose N=100 paired seeds/task/condition, or N=50 if the budget requires the fallback. Defer optional ablations first. Do not change sample size after observing main outcomes.

## Evaluation and analysis

Log task, condition, method, seed, source/model/data/config hashes, success, cumulative steps, rewind steps, alarms, perturbation onset, termination reason and wall-clock cost. Select representative video seeds before looking at results.

Primary outcome: success over all episodes. Recovery success within alarmed subsets is secondary because intervention changes subset membership. Report steps, retries, unnecessary rewinds, abort rate and latency including rendering/inference/rewind.

Use Wilson 95% intervals and paired percentile-bootstrap difference intervals. In each perturbed task/condition compare SG versus blind retry, SG versus random-K, and failure-aware versus SG. This gives 2 tasks x 4 perturbed conditions x 3 comparisons = 24 exact McNemar tests, with one Holm family.

Measure detector TPR/TNR/balanced accuracy on unmodified rollouts using a defined labeling rule. Evaluate threshold behavior after recovery separately. Compare early-abort and no-abort runs on paired seeds to estimate discarded successes.

## Final deliverables

- Reproducible setup, pinned dependencies and a small example run.
- Training, simulation and analysis code; locked config and seed lists.
- Dataset/model locations and hashes, without embedding large artifacts in Git.
- Episode tables, figures and prespecified example videos.
- English final report covering methods, evidence, uncertainty, negative outcomes and limitations.
- English slides with the problem, recovery pipeline, results, example and limitations.
- Contribution table grounded in real commits, not the proposal's planned division of work.

A target improvement is a hypothesis, not a promised result. Synthetic fixtures, setup checks and actual learned-policy experiments remain distinct in every report.
