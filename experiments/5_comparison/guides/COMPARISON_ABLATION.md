# One-notebook real Can comparison and component ablations

Use [notebook 17](../notebooks/17_can_comparison_ablation.ipynb) after inspecting the real notebook-15 integration output. Do not start another long training or calibration run. The new workflow does not change an already running notebook 15; each notebook carries its own source snapshot.

## Kaggle inputs and settings

The same four input roles as notebook 15: prepared Demonstrations, full selected SG-10 v3 policy output, full SG-09 score output and completed real alarm calibration. GPU T4 x2, Internet on. One worker is used per available GPU, up to two; one-GPU sessions are supported. The renderer remains explicitly EGL device 0, independently of each worker's CUDA device. Source and artifact identities are checked.

First code-cell defaults are five paired starts per condition, four hours of soft evaluation time, and two GPU workers. The declared grid has seven methods and five conditions, **175 planned episodes**. Setup time is additional; four wall hours with two workers can consume roughly eight GPU-hours before setup/cleanup overhead. Choose these values before comparison outcomes are inspected. The session limit may leave planned episodes unfinished; the output retains that incompleteness.

This is an exploratory Can-only comparison, not the full two-task proposal and not its 50-start fallback. Initial +4 cm pose shift is not verified outside the training distribution. Object changes have an explicit coordinate envelope but no collision-free certification. Full rendering/history behavior is retained: both camera frames and all physical-step videos are recorded without a new inference/render approximation.

## Conditions and contrasts

Each seed/condition is a block containing all seven methods: policy, detect-stop, blind retry, random-K, SG-Recover, failure-aware and early-abort. Workers own whole blocks; method order is deterministically rotated between blocks. Before executing actions, the run records a hash of initial joint position/velocity and camera position. Unequal/missing initial identities invalidate the affected paired comparisons while retaining the raw outcomes.

Conditions use the existing disturbance component: nominal; Can +4 cm world y once at physical step 48; initial Can +4 cm world x; forced open command at physical steps 48–51; and persistent agentview +10 cm world z. Every rewind step advances the same event clock. Requested and actually applied commands are recorded separately. These exact settings are locked for this exploratory run by its protocol hash; they are not automatically promoted into the draft main protocol.

| Contrast | Interpretation |
| --- | --- |
| SG minus blind retry | Recovery reference; candidate count and choice both differ |
| SG minus random-K | Controlled contribution of score-based choice; both score K candidates |
| Failure-aware minus SG | Contribution of failed-chunk penalty; actual memory-use count is reported |
| Early-abort minus SG | Contribution of the abort rule; compare successes lost and steps saved |

The early-abort implementation uses ordinary score ranking, not the failure-aware penalty. An episode with no rewind or no recovery candidates does not establish an activated ranking ablation. An event with no memory counterpart does not establish an activated failed-memory ablation.

## Progress, time limits and recovery from interruption

Setup prints each command start/end and records complete output. A setup command exceeding 15 minutes fails visibly and still reaches the archive cell. GPU availability is checked before simulator installation. Workers report model loading, simulator construction/reset, the first physical step, each 40-step milestone and episode completion. Check `comparison.log`, `artifacts/worker-*.log`, `worker-*-heartbeat.json` and `progress.json`.

The four-hour soft deadline is checked between episodes, without looking at success or significance. An episode wall time above 20 minutes raises an error at its next physical-step callback; this is censored/error evidence, not a task-failure label. A final hard grace limit handles unresponsive workers. A sudden platform kill can still interrupt encoding or the next archive refresh; preserve the saved output version.

Each completed episode is persisted atomically after closing its video and hashing its evidence. `partial-comparison-report.zip` is refreshed approximately every three minutes while the coordinator runs, and again at finalization. It includes partial telemetry and logs but omits unclosed videos. The final notebook archive cell creates **sg-recover-comparison-ablation-report.zip** before optional previews, including handled input/setup/launch failures.

To continue a partial run, attach its full saved output as an optional fifth input and set `RESUME_RUN` to the prior run root containing `comparison-protocol.json`. Keep the same protocol and runtime-source hashes. Completed robot failures are valid completed episodes and are not rerun to seek a success. Evidence corruption or source/protocol mismatch is rejected. Failed/interrupted attempts are retained under `previous-attempts` before a new attempt. Do not change severity, N or source while calling the result the same prespecified run.

## Outputs and analysis

Every completed episode retains MP4, initial/final PNG, physical-step CSV/JSONL, disturbance events/specification, engine result, candidate scores, selected normalized action chunks, monitor/rewind/selection events, PNG/SVG traces, timings and evidence hashes. Files remain in the archive even when only eight deterministically ordered videos are previewed in the notebook.

Root tables include episodes, per-method/condition summaries and paired component contrasts. Summaries show planned, completed, error and unattempted counts; success among completed executions; planned-denominator uncertainty bounds; Wilson intervals; actual external intervention/rewind/memory activation; physical steps; median/p95 sampling-selection wall latency. Errors are never silently converted into robot failures or excluded without visible counts. Complete-pair effect estimates may nevertheless be biased by errors/incomplete runs.

Four summary figure pairs (PNG and SVG) show success/completeness, paired effects/physical steps, intervention activation, and latency/termination states. Each episode also has learned-score/threshold, object/hand motion and requested/applied-gripper traces. Paired bootstrap intervals and exact McNemar values are exploratory with this small N. Holm adjustment retains the fixed 12-test primary family across four perturbed conditions, including unobserved family cells conservatively as p=1; early-abort and nominal comparisons are secondary. No post-intervention conformal guarantee or independent detector-accuracy claim is made.

Inspect notebook 15 before launching 17. A two-hour notebook-15 runtime cannot be diagnosed from the GPU selection alone. Notebook 15 uses GPU 0 only and renders both cameras every physical step, unlike the faster baseline evaluator that renders only necessary frames. Its setup captures command output until return. The last log stage and completed-episode count distinguish slow rendering/inference from stalled setup; do not cancel a running saved version solely because an unrelated interactive editor appears empty.
