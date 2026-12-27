# Current project status

The next execution is the **disturbed real-policy comparison and component ablations in notebook 17**. Notebook 15 completed all 14 nominal episodes successfully, with no alarms or rewinds. No further Can training or rerun of completed diagnostic notebooks is currently scheduled. Gonca owns all remaining work. [Finishing plan and acceptance gates](docs/FINISHING_PLAN.md).

## Evidence and readiness

| Work package | Current evidence | Remaining gate |
| --- | --- | --- |
| Data and simulator interface | Can/Square input audits and simulator checks; Can demonstration replay 3/3 | Preserve data and runtime identities |
| Selected Can manipulation policy | Contributor reports 17/20 fresh successes at step 10,300 versus older model 5/20 | Obtain full SG-10 v3 output and independently import its evidence |
| Learned scores and alarm | Contributor reports fitted logpZO/RND, a small ranking effect and 200 successful calibration runs | Obtain SG-09 scores and completed real calibration output; audit raw reports |
| Physical robot-only return | Notebook 14 component passed; 30 physical rewind steps; about 0.106 mm final error | Validate behavior within learned-policy recovery, including contacts and cumulative budget |
| Real integrated recovery | Notebook 15: 14/14 nominal successes on two starts, 0 errors, 0 alarms/rewinds | Normal model/score/band wiring passed; actual alarm-driven recovery remains to be exercised under disturbances |
| Disturbances | Five components implemented; notebook 16 and six new local tests prepared | Real mechanics output and learned-runner integration; provisional settings are not main protocol |
| Main comparison | Seven methods and statistical utilities exist | Measure full recovery throughput; lock scope/settings/seeds/N; execute paired evaluation |
| Final deliverables | Evidence-backed English report draft prepared | Fill audited experiment tables, then produce slides, selected videos and release index |

Latest local suite: 169 tests run, 143 passed, 26 skipped. This is software validation, not a learned recovery success rate. [Validation record](reports/comparison-ablation-local-validation/summary.json).

## Immediate Kaggle action

Open [17_can_comparison_ablation.ipynb](notebooks/17_can_comparison_ablation.ipynb), attach the same four inputs as the completed notebook 15, select GPU T4 x2 and Internet, check the first-cell READY states and declared grid, then Save Version / Save & Run All once. The default is an exploratory 175 planned episodes with a four-hour soft evaluation limit. Keep the saved version and download `sg-recover-comparison-ablation-report.zip`. [Guide](docs/COMPARISON_ABLATION.md).

Inspect the first disturbed blocks for errors, alarms, actual rewind/candidate/memory activation and equal initial-state identities. Nominal 14/14 does not establish recovery effectiveness. [Audited notebook-15 result](reports/2026-12-27-real-recovery-nominal-pilot/README.md).

## Completion boundary

No integrated recovery advantage has been demonstrated. The baseline model's reported success does not establish that SG-Recover improves it. A controlled negative comparison is a valid research outcome; missing measurements are not results.

The original proposal includes Square as well as Can. Current integration and contributor config focus on Can, but the final scope decision and deviation must be explicit before main evaluation. The original two-task proposal is not complete. No new percentage is assigned: component readiness, executed results and remaining gates are more useful than notebook count.

See the [final report draft](docs/FINAL_REPORT_DRAFT.md), [proposal commitment audit](docs/PROPOSAL_PROGRESS_AUDIT.md) and [historical status snapshots](STATUS_HISTORY.md). Earlier percentages, old-policy 0/3 results and separate contributor task assignments remain historical records.
