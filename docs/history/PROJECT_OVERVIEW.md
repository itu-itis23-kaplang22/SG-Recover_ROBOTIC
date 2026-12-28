# Project purpose, progress and remaining research

SG-Recover studies whether a generative robot policy can recover more reliably by selecting fresh action plans using learned scores, under the same retry and control-step budget as simpler alternatives.

## Intended approach

1. Learn a two-camera flow-matching policy from successful Can/Square demonstrations. It predicts 16 absolute-action targets from two observations; execute indices 1–8, observe again and replan.
2. Freeze the policy and learn observation familiarity and action-conditioned novelty scores (logpZO and RND) from fit demonstrations only. Numerically validate their inputs/reductions against the intended source behavior.
3. Use fresh successful calibration rollouts to fit the functional conformal alarm band. Keep calibration, demonstration validation and main evaluation separate.
4. When an alarm occurs, return only the robot to an eligible earlier pose while leaving objects and the physical scene in their current states. Refresh observations and sample multiple fresh candidate plans. Rank them by the learned proxy scores, optionally avoiding failed attempts. Policy weights stay frozen during recovery.
5. Compare against ordinary execution, stop-on-alarm, blind retry and compute-matched random candidate selection. Test failure-aware ranking and early abort under the same seeds, disturbances, retry limits and cumulative action budget.

An alarm or a low score does not guarantee failure/safety. The research question is whether the complete intervention improves measured task success and efficiency over these controls.

## Current evidence

Latest notebook 12: human controls 3/3, frozen Can policy 0/3 with no grasp, all from matched starts. Stored/live RGB inputs differ in predicted-action precision. [Verified result](../../experiments/2_can_policy/evidence/2026-12-23-can-matched-policy/README.md). The [full proposal audit](PROPOSAL_PROGRESS_AUDIT.md) records the 45% work estimate, exact remaining commitments and methodological deviations; earlier milestone statements below remain historical.

- Data preparation, source/file identities, trajectory separation and streaming inputs have passed recorded checks.
- Both modern simulator tasks passed camera/physics pose-hold checks.
- The recovery/ranking/calibration core has offline behavioral tests, but is not yet validated with the real trained policy end to end.
- The full 278M-parameter policy runs on Tesla T4. The latest report confirms completion of the initial 1,000-step stage for both tasks, with exact serialized continuation tests passing.
- Can's displayed held-out flow MSE improved to approximately 0.1214 on eight fixed windows. The old deployed interface achieved 0/3 for each task, but video/source review found that live RGB rows were inverted relative to stored training images. Notebook 06 subsequently completed one corrected-input trial per task, both unsuccessful at 400 steps. The correction alone did not establish baseline capability; recorded-observation diagnostics and interface checks are the next gate.
- The Can extension subsequently reached step 3,500. On identical expanded recorded validation windows, position error fell from 4.78 cm to 3.22 cm and rotation error from 11.28 to 7.95 degrees. The matched modern-simulator pilot remained 0/3 before and 0/3 after. [Complete evidence](../../experiments/2_can_policy/evidence/2026-12-18-can-extension-complete/README.md) includes all six videos and verified update/source records. Offline learning improvement has not established baseline task capability.
- Executed notebook outputs and complete report/video evidence are archived. Pilots loaded checkpoints from saved cloud outputs and recorded hash checks; actual weight bytes remain external to Git.

## Progress estimate

Approximately **45% of the overall project scope (roughly 40–50%)**, a rough engineering/research-work estimate rather than a measured completion fraction, model accuracy or success rate. Planning, data/environment setup and initial implementation/training are substantial, while score fitting, live-policy recovery integration, calibration, controlled evaluation and result-based deliverables remain outstanding.

The configured first training stage completed all 2,000 optimizer updates across both tasks. Completing that narrow budget is not overall project completion and is not evidence of sufficient policy quality.

## Next decisions

1. Preserve and verify actual weights in durable cloud outputs; retain the measured storage and continuation evidence.
2. The recorded-observation diagnostic and bounded Can extension are complete. Inspect preserved live grasp/contact, command tracking and scene/interface behavior; establish compatibility before a matched-state demonstration-action replay or another long training expansion.
3. Establish reliable baseline manipulation behavior, choose the resulting checkpoint from measured diagnostics/rollouts and freeze policy/encoder before score fitting. The step-3,500 model is an experimental candidate, not yet a validated manipulation baseline.
4. Train logpZO/RND using fit-only features, calibrate the alarm with separate successful rollouts and integrate physical robot-only rewind/candidate selection.
5. Run a throughput/perturbation pilot, lock the paired protocol within the available compute budget, then run main comparisons and statistical analyses.
6. Write the final English report, plots, slides and reproducibility guide from those actual results.
