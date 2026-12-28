# SG-Recover: score-guided recovery for generative robot policies

Status: evidence-backed working draft, not a completed experimental paper. Integrated learned recovery and the main benchmark have not yet executed in the supplied evidence. Pending tables must remain visibly pending until audited results exist.

## Abstract

SG-Recover studies whether a frozen generative manipulation policy can recover from an alarm by physically returning only the robot to an earlier eligible pose and selecting fresh action chunks using learned scores. The implementation includes blind retry, compute-matched random selection, score-guided selection, failed-action avoidance and early abort under a common cumulative execution budget. Modern-simulator interface checks, demonstration replay and a physical rewind component have been executed and archived. Contributor records report a selected Can policy succeeding in 17 of 20 fresh starts and a conformal alarm fitted from 200 successful rollouts. The integrated pilot completed 14 of 14 nominal episodes without an alarm; no recovery advantage or main-benchmark success rate is established. This draft separates component evidence, reported model results and the remaining paired experiment.

## 1. Research question

An alarm detects unusual behavior but does not specify how to recover. The primary question is whether score-guided selection after a robot-only rewind improves task success over blind retry and an equally sampled random candidate. Secondary questions concern the value of avoiding failed action chunks and the cost/benefit of aborting anomalous retries early. A positive effect is a hypothesis, not a required outcome.

The original proposal includes Can and Square, seven methods and five conditions. Current integration uses Can. If final evaluation is Can only, explicitly record Square as future work and disclose the reduced scope. See the preserved [proposal](../source/proposal.pdf) and [commitment audit](PROPOSAL_PROGRESS_AUDIT.md).

## 2. Data and frozen manipulation policy

The project prepares 200 successful demonstrations per task with a trajectory-level 160/40 fit/validation split. Inputs use two 84-by-84 camera streams and proprioception. The flow policy conditions on two observations, produces a 16-action horizon and executes indices `[1:9]`, eight actions per replan. Normalization and the conversion between 10D policy actions and physical 7D absolute commands are explicit.

The selected Can checkpoint is training step 10,300, held in SG-10 version 3. Live settings are recorded-demonstration appearance, 20 sampling steps and fp16 sampling. Reusing a policy with different settings does not reproduce the reported result. Score fitting and calibration must match the selected identity. Large model bytes remain in durable saved cloud outputs instead of Git.

| Artifact | Expected SHA-256 |
| --- | --- |
| Selected Can policy | `2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd` |
| Frozen score bundle | `25aa9df3f3070187b6bf09ce6a448f8f2fe0cad6f20a2f925a65c67e26802b30` |
| Reported real calibration band | `74796f9b1dbe1ce6694e365276bf166bc162884e2e96dcbb05ba187f8d74ad77` |

The integration gate verifies the policy and scores plus matching calibration identities and metadata. These expected hashes are provenance requirements, not evidence that all cloud files are currently available locally.

## 3. Alarm and recovery method

A frozen logpZO observation score is compared with a split-conformal one-sided band at alpha 0.05. The reported calibration uses 100 successful rollouts for shape and another 100 for the threshold. Variable-length alignment uses active shape runs, no padding, at least 20 supporting runs and a held tail. Failed attempts are retained for analysis but excluded from the success-only band fit.

On an alarm, the engine selects a sufficiently old eligible checkpoint and moves the robot through lift, traverse and descent, preserving the current gripper command. It does not restore historical objects or simulator time. Fresh observations rebuild policy history. Physical rewind steps consume the same 400-step budget as policy actions.

The design uses at most two rewinds, a minimum checkpoint age of 16 control steps, eight fresh candidates and five recovery replans. Score-guided selection chooses the lowest frozen action-conditioned RND score. The failure-aware variant additionally penalizes similarity to failed chunks. Early abort checks anomalous behavior after two retry steps. The physical controller uses grip-site orientation while the trained observation interface retains its expected body quaternion.

| Method | Intended comparison role |
| --- | --- |
| `policy` | No intervention |
| `detect_stop` | Alarm without recovery |
| `blind_retry` | Same rewind with one fresh candidate |
| `random_k` | K scored candidates with uniformly random selection |
| `sg_recover` | K candidates, lowest score selected |
| `failure_aware` | Score-guided selection with failed-chunk penalty |
| `early_abort` | Score-guided recovery with the early-abort rule; no failed-chunk penalty |

The implementation follows the pinned upstream RND reduction (sum of per-step L2 distances), while the proposal writes a squared norm. This deviation must be stated. The frozen-policy conformal false-alarm guarantee does not transfer unchanged to intervention or disturbance trajectories.

## 4. Experimental protocol to complete

Use paired initial states and disturbance schedules across all declared methods. The five planned conditions are nominal, object displacement, shifted initial object pose, temporary gripper opening and a persistent 10 cm camera shift. Component-test shifts and onsets are provisional; initial-pose membership outside the training distribution is not verified. Final ranges, onset, validity checks, seeds, sample count and source/config hashes must be locked before main testing.

For Can alone, seven methods by five conditions by 50 or 100 starts gives 1,750 or 3,500 episodes. The original two-task proposal doubles these totals. Choose the final size using separate full-recovery throughput measurements, with a documented scope decision. Report errors and incomplete pairs explicitly.

Primary outcomes are task success and paired success differences. Secondary outcomes include physical steps, rewinds, aborts and latency. Use Wilson intervals, paired bootstrap intervals, exact McNemar comparisons and the declared Holm family. Independent unmodified-policy rollouts are needed for detector true/false alarm evaluation; the calibration sample does not supply independent detector accuracy.

## 5. Results available before the main experiment

| Evidence | Result | Status and interpretation |
| --- | --- | --- |
| Matched demonstration replay, notebook 11 | 3/3 tested demonstrations replayed successfully | Imported report; validates the tested interface, not learned-policy success |
| Matched old-policy diagnosis, notebook 12 | Human commands 3/3; step-3,500 policy 0/3 | Imported report; describes the old checkpoint, not the selected step-10,300 model |
| Selected Can model, SG-10 v3 | 17/20 fresh starts versus 5/20 for the older model | Contributor-reported paired confirmation; raw output still needs independent import |
| Score fitting, SG-09 | logpZO shuffled-feature AUROC 1.000; RND validation-versus-fit AUROC 0.998 | Contributor-reported; strong RND fit/validation separation indicates memorization concerns, not recovery gain |
| Held-out RND ranking | Lowest-score versus random position error difference -0.19 cm, reported 95% interval -0.25 to -0.13 cm | Contributor-reported proxy; small benefit against one reference chunk, not a manipulation-success effect |
| Real alarm calibration | 200 successes from 235 attempts; band quantile 4.686 | Contributor-reported fit; not independent detector accuracy |
| Physical rewind, notebook 14 | 30 rewind steps; approximately 0.106 mm final position error | Imported report; physical component passed without a learned alarm or recovery policy |
| Integrated real-policy pilot, notebook 15 | 14/14 nominal episodes on two starts; no alarms or rewinds | Imported report; validates wiring, recovery not exercised |
| Square policy, notebook 18 | 10/10 fresh starts versus 0/10 for the starting weights; 200/256 (78.1%) during calibration | Imported reports; baseline learning, no Square recovery comparison |
| Square scores and alarm, notebook 18 | RND validation-versus-fit AUROC 0.994; band quantile 4.452; 43 of 56 failures alarmed | Imported report; RND memorisation, and one unusual success widens the late threshold |
| Disturbance mechanics, notebook 16 | Implemented and locally tested; cloud result pending | Scripted mechanics only, no trained-policy comparison |

Sources: [replay report](../reports/2026-12-23-can-replay-diagnostic/README.md), [matched-policy report](../reports/2026-12-23-can-matched-policy/README.md), [training record](decisions/0005-fast-can-training.md), [score/calibration record](SCORE_MODELS.md), [physical rewind report](../reports/2026-12-23-physical-rewind-complete/README.md), [nominal pilot](../reports/2026-12-27-real-recovery-nominal-pilot/README.md), [Square baseline](../reports/2026-12-27-square-baseline-confirmation/README.md), [Square scores and calibration](../reports/2026-12-28-square-scores-calibration/README.md), [earlier input-gate failure](../reports/2026-12-25-recovery-input-gate/README.md), [local disturbance validation](../reports/disturbance-components-local-validation/summary.json).

### Integrated recovery results: pending

| Required output | Current state |
| --- | --- |
| All 14 nominal pilot episode records and termination states | Complete |
| Learned alarms and actual rewinds, with physical budget audit | Pending |
| Paired main success table by condition and method | Pending protocol lock and evaluation |
| Paired effect intervals and multiplicity-adjusted comparisons | Pending main outcomes |
| Independent detector rates and latency summaries | Pending separate evaluation |
| Failure cases, representative videos and optional ablations | Pending experiment archive |

Do not turn missing cells into zero success, or treat a setup failure as a failed robot task. Do not infer recovery benefit from training loss, reference-action distance, demonstration replay or physical return precision.

## 6. Discussion and limits

The project has established useful implementation evidence: recorded data can drive the modern interface, a learned Can baseline has a promising reported success rate, and robot-only return can be executed and budgeted. The reported RND ranking effect is small, so the main experiment may show little advantage over random-K. That outcome would be informative if the comparison is controlled and uncertainty is reported.

Remaining limits include raw training/calibration evidence import, modern-versus-legacy simulator differences, initial-shift distribution membership, physical contact/placement validity, post-intervention calibration behavior, and the unresolved Square commitment. A coordinate envelope does not certify collision-free rewind or placement. The main scientific question remains open until integrated paired outcomes are available.

## 7. Reproduction and release checklist

Retain code commit, pinned upstream identity, package versions, artifact hashes, protocol/config hash, all planned seeds, per-episode raw outcomes/events/physical telemetry, error records and video locations. Keep actual checkpoints in saved cloud outputs and publish durable references. Preserve both successes and failures. Complete the contribution record from verified work history. Produce presentation slides and selected videos from the same audited tables as the report.

Current next execution: [notebook 20, Gonca's half](../notebooks/20_can_main_gonca.ipynb). The submission sequence and acceptance gates are in the [finishing plan](FINISHING_PLAN.md).
