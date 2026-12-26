# Current project status

The next execution is the **real recovery integration pilot in notebook 15**. No further Can training or rerun of completed diagnostic notebooks is currently scheduled. Gonca owns all remaining work. [Finishing plan and acceptance gates](docs/FINISHING_PLAN.md).

## Evidence and readiness

| Work package | Current evidence | Remaining gate |
| --- | --- | --- |
| Data and simulator interface | Can/Square input audits and simulator checks; Can demonstration replay 3/3 | Preserve data and runtime identities |
| Selected Can manipulation policy | Contributor reports 17/20 fresh successes at step 10,300 versus older model 5/20 | Obtain full SG-10 v3 output and independently import its evidence |
| Learned scores and alarm | Contributor reports fitted logpZO/RND, a small ranking effect and 200 successful calibration runs | Obtain SG-09 scores and completed real calibration output; audit raw reports |
| Physical robot-only return | Notebook 14 component passed; 30 physical rewind steps; about 0.106 mm final error | Validate behavior within learned-policy recovery, including contacts and cumulative budget |
| Real integrated recovery | Notebook 15 is implemented; supplied attempt stopped at input discovery, zero episodes | Run the updated first cell until all four input roles are READY, then run all 14 pilot episodes |
| Disturbances | Five components implemented; notebook 16 and six new local tests prepared | Real mechanics output and learned-runner integration; provisional settings are not main protocol |
| Main comparison | Seven methods and statistical utilities exist | Measure full recovery throughput; lock scope/settings/seeds/N; execute paired evaluation |
| Final deliverables | Evidence-backed English report draft prepared | Fill audited experiment tables, then produce slides, selected videos and release index |

Latest local suite: 160 tests run, 134 passed, 26 skipped. This is software validation, not a learned recovery success rate. [Validation record](reports/disturbance-components-local-validation/summary.json).

## Immediate Kaggle action

Open [15_can_recovery_integration_pilot.ipynb](notebooks/15_can_recovery_integration_pilot.ipynb). Attach the prepared Demonstrations Dataset, full SG-10 v3 model output, SG-09 score output and the completed real alarm calibration output. Run its first code cell only. All four roles must say READY before the full GPU run. If not, retain `sg-recover-input-check.zip` to identify the exact blocker. [Full instructions](docs/REAL_RECOVERY_PILOT.md).

Notebook 16 is an optional input-free CPU mechanics check while artifact access is pending. It does not replace or add an input requirement to notebook 15. Older notebooks remain evidence, not a list to rerun.

## Completion boundary

No integrated recovery advantage has been demonstrated. The baseline model's reported success does not establish that SG-Recover improves it. A controlled negative comparison is a valid research outcome; missing measurements are not results.

The original proposal includes Square as well as Can. Current integration and contributor config focus on Can, but the final scope decision and deviation must be explicit before main evaluation. The original two-task proposal is not complete. No new percentage is assigned: component readiness, executed results and remaining gates are more useful than notebook count.

See the [final report draft](docs/FINAL_REPORT_DRAFT.md), [proposal commitment audit](docs/PROPOSAL_PROGRESS_AUDIT.md) and [historical status snapshots](STATUS_HISTORY.md). Earlier percentages, old-policy 0/3 results and separate contributor task assignments remain historical records.
