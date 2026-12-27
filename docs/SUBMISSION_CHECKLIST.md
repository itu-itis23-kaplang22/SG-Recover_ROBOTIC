# Final submission requirements and experiment priorities

Source: the course's final-submission instructions supplied by the project owner. This checklist supersedes any earlier suggestion that a Markdown report alone is a final deliverable. The current Markdown report remains a working manuscript.

## Required files

| Deliverable | Required format and acceptance check | Current state |
| --- | --- | --- |
| Project report | LaTeX using the provided IEEE Conference template; PDF, 5–8 pages, never above 8 | Working manuscript exists; final template conformity, compilation and page count pending |
| Presentation video | Maximum 7 minutes; every member actively presents; accessible YouTube link in a `.txt` file | Recording, upload and link file pending |
| Presentation slides | PDF; content agrees with the report and recorded presentation | Pending |
| Complete codebase | One `.zip`; source, required configs, notebooks, dependency/reproduction instructions and third-party license notices | Repository exists; final release ZIP pending |

The report must contain Project Description, Related Work, Problem Definition, Methodology, Experiments, Results and Discussion, Conclusion and Future Work, **Team Roles and Individual Contributions**, and References. Contributions must identify concrete tasks/components for each member and be checked against the work history. This mandatory section must not be replaced with a generic equal-contribution sentence. Do not attribute all work to the current execution owner.

The preserved proposal already uses `IEEEtran` in conference mode (`source/main.tex`). It is a starting point, not evidence that a separately provided instructor template has been checked. Final report preparation must use the supplied template and verify its author block, style and page count. Do not submit the proposal as the final report. Record the original scope and any unfinished/reduced components explicitly.

## Minimum scientifically useful experiment sequence

1. Connect the four real inputs and execute notebook 15. Its 14 nominal episodes are an integration pilot, not the main result table.
2. Audit real model/score/band identity, runtime errors, physical-step accounting and actual intervention activation. A method that never activates cannot demonstrate recovery effectiveness.
3. Lock and run a paired learned-policy comparison with the available deadline/throughput budget. Keep the policy-only reference and directly test SG-Recover against blind retry and random-K. Preserve every planned record, including errors.
4. Use the already implemented component contrasts below where both treatments are actually exercised. Report effect sizes and paired uncertainty; small samples and scope reductions must remain explicit. No deadline-driven claim of statistical certainty is allowed.
5. Finish report/slides/video/release before the deadline. If an experiment cannot finish, report its absence, not an invented result or a completed-proposal claim.

| Question | Controlled comparison | Why it is useful |
| --- | --- | --- |
| Does candidate scoring help? | `random_k` versus `sg_recover`, same K and same scoring work | Removes score-based choice while preserving the candidate/scoring budget |
| Does failed-action memory help? | `sg_recover` versus `failure_aware`, same K and shared recovery settings | Adds the failed-chunk penalty; interpret only episodes where relevant memory is used |
| Does early stopping save work at a cost? | `sg_recover` versus `early_abort`, same ranking and recovery settings | Adds the two-check abort rule; report steps saved and paired successes lost |

The actual engine maps `early_abort` to ordinary score ranking, not failure-aware ranking. Comparing it only against `failure_aware` would change two components and would not isolate early abort. Blind retry versus SG-Recover is an important baseline comparison but changes both candidate count and selection; it is not a clean K-only ablation.

These variants are implemented, but **no completed real-policy ablation results are currently archived**. A model checkpoint comparison, offline action error, scripted rewind or synthetic engine test is not a completed SG-Recover ablation. Candidate-count, penalty-strength and rewind-depth sweeps remain optional; do not start a new policy-training sweep before the primary experiment and deliverables.

If the evaluation is smaller than the proposal's fallback, label it exploratory and give its actual tasks, conditions and N. The experiment manifest must be fixed before main outcomes are inspected. The current 50/100 paired-start targets do not authorize claiming those counts when only the pilot has run.

## Evidence and presentation checks

The report needs one clearly sourced main comparison table, a concise component/ablation table if executed, measured uncertainty, representative success/failure videos and a limitations paragraph. Separate contributor-reported results from independently imported archives until those outputs are audited. Do not call calibration success detector accuracy or call a physical rewind component a learned recovery success.

Use a timed presentation that covers introduction/motivation, related work, gap/objectives, methodology, experimental setup, results, discussion and conclusion within seven minutes. Both team members must have a substantive speaking role. Reserve time for the actual results and limitations rather than spending most of the video on setup history.

For Q&A, both members should be able to explain policy inputs/actions, why normalization occurs once, calibrated alarms and their limits, robot-only versus simulator-state rewind, the common budget, random-K compute matching, RND weakness, and which experiments actually ran.

Do not commit credentials or temporary environments. The code ZIP should provide source/configuration and external checkpoint identities/instructions; large weights and caches are not substitutes for source. Verify that extracted code can locate its documented entry points and that the YouTube link opens for another viewer. Do not upload a video or publish a link without the owner's explicit authorization.
