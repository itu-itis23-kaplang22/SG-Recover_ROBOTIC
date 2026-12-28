# Current proposal-completion checkpoint

The detailed notebook-12 audit below is historical, including its 45% estimate and separate task assignments. Use the [finishing plan](FINISHING_PLAN.md) for current execution. Gonca owns all remaining work.

Since that audit: contributor records report a useful selected Can model, fitted logpZO/RND and real alarm calibration; their full cloud evidence still needs import. Notebook 14 physically passed robot-only rewind. Notebook 13's supplied appearance comparison was incomplete because its recorded-appearance worker failed before simulation; its error is documented and corrected, with no completed paired appearance conclusion. Notebook 15 wires the real selected policy, scores, band and live adapter, but the supplied attempt stopped at input discovery with zero episodes. Notebook 16 prepares five disturbance components; its cloud outcome is pending.

The central scientific question is still unanswered: no integrated learned-recovery gain or paired main benchmark has been demonstrated. The original Square task, declared scope, locked perturbations and sample count remain completion issues. Do not replace an old work estimate with an unsupported new percentage.

---

## Historical audit at notebook 12

# Proposal commitments versus verified project evidence

Assessment after notebook 12 run `20261223T184726744729Z`. Source: the preserved five-page [proposal](../proposal/proposal.pdf) and [LaTeX source](../proposal/main.tex). This audit covers the current local Gonca branch and supplied evidence, not unseen collaborator GPU runs. Notebook 12 completed its diagnosis but did not establish learned task success or recovery gains. [Imported result](../../experiments/2_can_policy/evidence/2026-12-23-can-matched-policy/README.md).

## What the proposal actually promises

The research question is whether, after a calibrated FAIL-Detect alarm, **robot-only rewind plus score-guided selection of fresh actions** improves outcomes against blind retry and compute-matched random selection. A failure-aware variant avoids the previous failed chunks; a separate early-abort variant measures saved retries and discarded successes. The proposal allows inconclusive or negative findings. A ten-percentage-point improvement is a target effect, not a guaranteed result.

Therefore training a model or successfully replaying human commands cannot complete the central research contribution. Conversely a failed diagnostic is useful evidence rather than lost work, provided the remaining controlled experiment is completed and the claims match the results.

## Commitment ledger

| Proposal commitment | Verified state | What remains |
| --- | --- | --- |
| Section II: Can and Square; 200 successful demos per task; two 84x84 cameras, proprioception, absolute actions, recorded versions/hashes | Data preparation and input checks executed; original files/splits and input code preserved | Keep the locked identities in all later runs |
| Section IV-A: frozen flow policy, two observations, horizon 16, eight executed actions | Full 278M model trained initially for both tasks; Can extended to step 3,500; frozen inference executed | Establish useful manipulation capability and freeze the policy for each task; Square remains unresolved too |
| Section IV-A: learned logpZO observation score and action-conditioned RND | Code, fitting notebook and local implementation validation exist | Fit on real features from the selected frozen policies; verify scores and detector behavior on real rollouts |
| Section IV-A and V-E: one-sided CP band at alpha .05, using fresh successful executions | Finite-sample band code and synthetic checks exist | Collect 200 successful independent rollouts per task (100 shape, 100 quantile); validate variable-length alignment/modulation and fit real bands |
| Section IV-B: low-score eligible checkpoint, robot-only rewind with 5 cm lift, current gripper command, fresh history/randomness | Core checkpoint/path/budget logic and synthetic behavior tested | Connect and validate the learned-policy simulator adapter, physically execute robot-only rewind without restoring objects, test contact/workspace effects |
| Sections IV-C/D: K=8 fresh candidates for M=5 replans; RND and failure-aware ranking | Core selection and failure-memory logic tested; frozen score adapter implemented | Real trained-score batch sampling/ranking and physical recovery validation; no empirical ranking benefit yet |
| Section IV-E: two-step anomaly check, at most two rewinds, optional early abort | Core state machine has synthetic tests | Real-policy early-abort traces and paired no-abort outcomes |
| Section V-B: nominal plus object displacement, initial pose shift, brief gripper opening and persistent 10 cm camera shift | Draft protocol lists all five conditions | Several perturbation magnitudes/onsets/ranges remain null; implement/test the physical disturbance schedules and lock them before evaluation |
| Section V-C, Table I: seven methods with identical retries, cumulative execution and compute matching | Seven methods and cumulative accounting tested in synthetic engine | Run all methods on the actual learned-policy tasks under identical controlled schedules |
| Sections V-D/VI-A: 100 paired seeds per task/condition, 7,000 main episodes; prespecified fallback 50 seeds/3,500 after throughput pilot | Draft target and statistical utilities exist | Measure throughput, choose/lock the sample count before main testing, execute paired main episodes; no full main benchmark evidence supplied |
| Section V-D: success, steps, retries, aborts, unnecessary rewinds, median/p95 latency, detector TPR/TNR/BA/delay, Wilson/bootstrap/McNemar/Holm | Statistical functions and partial diagnostic telemetry implemented | Obtain valid experimental data and execute the analysis, including the 24 primary comparisons and paired abort analysis |
| Section V-E: K, lambda, early-abort and rewind-depth ablations | Configuration/core afford parts of the design | Lock and run ablations subject to the proposal's compute-priority rule; no result supplied |
| Sections V-E/VI: release source/config/hashes/seeds/checkpoints/outcomes/videos; joint final report/presentation/contributions | Extensive English repository documentation and original report/video evidence are preserved | Final research synthesis, presentation and contribution table; checkpoint bytes remain in durable cloud outputs, not Git |

## Explicit deviations and unresolved protocol choices

1. **Runtime:** current modern robosuite/MuJoCo is a documented compatibility adaptation rather than an exact legacy reproduction. Three successful command replays support the tested interface, not complete scene/controller equivalence. Floor/wall/light appearance still differs; recorded-style appearance requires a paired controlled test.
2. **Compute platform:** Kaggle is used instead of the proposal's Colab Pro feasibility plan, as requested by the project owner. Throughput and actual GPU/storage use still need to determine the final experiment budget.
3. **RND reduction:** the proposal equation uses a squared output norm. [Current implementation notes](../../experiments/3_scores/guides/SCORE_MODELS.md) explicitly follow the pinned source's sum of per-step L2 distances instead. This is a methodological deviation to justify and lock before fitting/calibration/evaluation; it is not exact equation-level completion of the proposal.
4. **Calibration alignment:** `configs/protocol.json` still flags variable-length alignment as unresolved; the scale estimator also requires source validation. A formula plus synthetic tests is not completed conformal calibration or a demonstrated empirical false-alarm rate.
5. **No failure-data fitting:** the unsuccessful diagnostic episodes are evidence for analysis, not automatic training/calibration data. Keep the success-only fitting protocol and evaluation separation.

## Work estimate: approximately 45 percent

This is a rough engineering/research-work estimate with uncertainty, not a measured fraction, model accuracy or task-success rate. The weighting below gives partial credit to implemented but unvalidated components. The main scientific experiment is still outstanding. A reasonable description is **roughly 40–50% of the full scope**, centered on 45%; notebook count is not a progress measure.

| Work package | Scope weight | Earned estimate | Basis |
| --- | ---: | ---: | --- |
| Data and input contracts | 10 | 10 | Verified Can/Square files, 160/40 split, two-camera windows and physical action conversion. |
| Simulator and visual interface | 10 | 8 | Pose holds and Can human replays pass; appearance differences remain under investigation. |
| Learned manipulation baseline | 20 | 10 | Both initial stages and Can continuation run; no successful learned Can matched-start episode in the new report. |
| Learned failure/selection scores | 10 | 4 | logpZO/RND source and local tests exist; real-feature fitting and failure detection remain unverified. |
| Successful-rollout conformal calibration | 10 | 2 | Band implementation exists; no supplied independent real-policy calibration collection. |
| Live recovery integration | 15 | 6 | Seven-method core and rewind/ranking/abort behavior have synthetic tests, not real-policy end-to-end validation. |
| Main experiments and statistical conclusions | 15 | 1 | Draft protocol and statistical utilities exist; prescribed paired recovery trials and ablations not supplied. |
| Reproducibility and final deliverables | 10 | 4 | Extensive source/config/report/video preservation; final research report, slides and contribution synthesis pending. |
| **Total** | **100** | **45** | Estimate, not measured performance |

The [machine-readable estimate](../../experiments/2_can_policy/evidence/2026-12-23-can-matched-policy/progress-estimate.json) records these weights and the proposal hash. The earlier 40% note was a rough estimate at an earlier milestone; this update does not imply that any research question has been answered by notebook 12.

## Next sequence and ownership

1. **Gonca:** preserve notebook 12 as the current-appearance control, then prepare a paired current-versus-recorded floor/wall/light test. Use the same frozen step-3,500 checkpoint, seeds, named starts, FP32, 100-step sampler and runtime. Verify only intended visual fields change; verify replay dynamics/state trajectories and report pixel/action/live differences. The prior run is evidence, not a substitute for same-runtime paired reruns. This next two-appearance comparison is planned, not yet executed.
2. **Büşra:** supply the T4 smoke result and perform the controlled Can training workflow. Preserve selected and resume checkpoints, their hashes, applied-update counts, curves and independent confirmation starts. Avoid duplicate Gonca training.
3. **Joint gate:** select and freeze policies with measured manipulation behavior. If visual alignment is insufficient, inspect recorded-input action error, reach/gripper timing and closed-loop distribution drift before choosing a training intervention. Do not present 3/3 human controls as learned-policy success or start calibration with failed trials.
4. **Büşra:** fit logpZO/RND on the frozen policy features and collect separate successful-rollout calibration data after locking alignment. **Gonca:** implement/validate the physical adapter, rewind and five disturbance conditions; these engineering tasks can proceed alongside training without claiming final recovery results.
5. Lock the throughput-informed paired protocol, run the seven-method comparisons/ablations, analyze results and produce the final English report/presentation.

Completing only Can or reducing the methods/conditions/seed count beyond the prespecified fallback would be a scope change to state explicitly, not a silent completion of the original Can-and-Square proposal.
