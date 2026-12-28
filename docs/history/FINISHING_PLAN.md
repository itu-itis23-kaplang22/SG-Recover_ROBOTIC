## Owner-directed experimental expansion

Before reporting, the owner requested Square and the remaining parameter experiments. [Notebook 18](../../experiments/6_square/notebooks/18_square_training_pipeline.ipynb) prepares the separate Square model/score/calibration gates; [notebook 19](../../experiments/5_comparison/notebooks/19_can_parameter_ablations.ipynb) prepares independent Can parameter ablations and an optional larger fresh-seed grid. The earlier recommendation to stop expanding tasks is superseded for these explicitly requested experiments. No result or runtime guarantee is implied. [Scope decision](../decisions/0007-reopen-square-and-parameter-experiments.md).

# Finish the project: remaining decisions and execution gates

This is the current execution plan. Earlier notebook instructions and work estimates describe their own milestones. Gonca owns the remaining work. The objective is a defensible measured comparison and a reproducible submission.

## Required delivery formats

The course requires a **5–8 page LaTeX IEEE Conference report PDF**, a **maximum seven-minute presentation video with every member participating**, an accessible YouTube link in a **.txt**, **slides as PDF**, and the complete **codebase as one ZIP**. Detailed individual contributions and all required report sections are mandatory. The Markdown manuscript is a working draft, not an accepted final report format. See the submission checklist and controlled ablation contrasts.

## Immediate action

Use the updated [notebook 15](../../experiments/4_rewind/notebooks/15_can_recovery_integration_pilot.ipynb), not another training notebook. Attach these four input roles:

| Role | Required saved material |
| --- | --- |
| Demonstrations | Prepared SG-Recover Demonstrations Dataset |
| Selected policy | Full SG-10 version 3 output: `artifacts/can/best.pt` and checkpoint metadata; selected step 10,300 |
| Frozen scores | Full SG-09 output: `artifacts/can/score-models.pt` and its identity metadata |
| Real calibration | Completed alarm-calibration output containing `calibration/band.npz` and its matching `summary.json`; this is not the appearance-comparison report |

Run only the first code cell initially. All four roles must read READY. A report ZIP without checkpoint bytes cannot replace a model input. If any role is MISSING or AMBIGUOUS, retain `sg-recover-input-check.zip`; fix that specific input instead of rerunning installation or training. Once ready: GPU T4, Internet on, Save Version / Save & Run All. Preserve the saved version and download `sg-recover-real-recovery-pilot-report.zip`.

## Four gates to submission

| Gate | Concrete output | Acceptance and next action |
| --- | --- | --- |
| 1. Execute the integrated system | Notebook 15: seven methods on two new nominal starts, 14 episode records, videos and physical telemetry | Identity gates pass; all expected records exist; no unhandled runtime errors; actual policy, scores and band are loaded. Audit alarms, eligibility, physical rewind, candidate ranking, history refresh and cumulative budget wherever activated. A successful episode with no alarm does not validate recovery. If none activate, use additional separate pilot starts, retaining all attempts, before claiming exercised recovery; never substitute a scripted alarm for learned evidence. |
| 2. Prepare and lock the comparison | Disturbance-enabled learned-policy runner plus a small separate throughput pilot; immutable protocol and source/config hashes | Wire the tested disturbance wrapper into the learned runner and preserve requested/applied commands. Validate actual interventions and their cumulative clocks. Fix magnitudes, onset, placement validity, method set, seeds, scope and sample count before inspecting main results. Notebook 16's settings are provisional and are not automatically a locked benchmark. |
| 3. Run and analyze the paired evaluation | Per-episode outcomes, timings, event traces, paired comparison tables, intervals and videos | Same initial state and disturbance schedule across methods; all physical steps share the budget. Preserve every planned episode and error; report missing pairs rather than discarding them. Analyze task success and the direct score-guided versus random-K / blind-retry comparisons. Optional ablations follow the main comparison if resources permit. |
| 4. Submit | Completed English report, slides, selected success/failure videos, reproduction instructions and artifact index | Replace pending result fields with audited measurements; state deviations and negative findings; check that every quantitative claim has a source. Record code/config identities and durable model locations. |

Gate 1 is prepared but not yet demonstrated: the supplied notebook-15 attempt stopped at input discovery and executed zero episodes. Gate 2 still requires learned-runner integration and measured throughput. No new notebook is needed merely to document these gates.

## Scope and budget decision

The recommended feasible delivery centers the working Can policy. Square remains an uncompleted commitment of the original two-task proposal; the current contributor config already lists Can only, but that does not establish owner approval or proposal completion. Record the final scope explicitly before main evaluation. Do not describe Can-only results as the full original experiment.

For Can with all seven methods and five conditions, 50 paired starts give **1,750 episodes** and 100 give **3,500**. The original two-task totals are 3,500 and 7,000 respectively. Measure full recovery cost before choosing N; calibration-only throughput cannot bound candidate sampling and rewind overhead. A smaller exploratory run can support a limited report, but is not the proposal's main benchmark. Preserve that distinction if time forces a reduced deliverable.

Keep evaluation starts separate from demonstration splits, training selection, calibration and all pilots. Use the existing evaluation seed range only after locking the protocol. Do not tune perturbations, the alarm or sample size on main outcomes. If a real implementation defect requires a change, version it and report which runs were invalidated and rerun under the same corrected protocol.

## Work to stop expanding

- Freeze the selected Can model and existing score/calibration identities for integration. Refit only if an identified incompatibility requires changing them.
- Keep notebooks 01–14 as evidence; do not rerun completed diagnostics to fill time or recover files already saved.
- Notebook 16 is an optional independent mechanics check while inputs are unavailable. Its completion is not an additional prerequisite to opening notebook 15.
- Finish the main comparison before optional presentation polish, new tasks, model architectures or extra ablations.
- Report the measured effect even if RND ranking fails to beat random choice. A well-controlled negative result answers the research question.

## Required final evidence

For each planned task/condition/method/seed: task outcome, cumulative physical steps, alarms, rewinds, aborts, termination/error state and timing. Keep episode events, telemetry and representative videos in the saved outputs. Summarize success with Wilson intervals and paired differences with bootstrap intervals; use the prespecified exact McNemar/Holm comparison family. The family depends on the final declared scope. Detector false-alarm and true-alarm estimates require separate unmodified-policy evaluation; calibration successes are not that evaluation, and an eventual task failure is not a frame-level failure-onset label.

The final report draft already contains the research question, method, verified implementation evidence, reported model/calibration evidence and explicit pending result tables. Complete it from the experiment archive rather than rewriting the project history.
