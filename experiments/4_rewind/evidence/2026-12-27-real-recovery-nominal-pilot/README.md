# Real frozen-policy integration: all fourteen nominal episodes completed

Notebook 15 run `20261227T140009851270Z` completed with `completed_integration_pilot`, setup OK and process return code 0. The selected Can policy, fitted scores and calibrated band were wired into the actual simulator adapter. Both tested nominal starts succeeded under every method, without a learned alarm or recovery intervention.

| Check | Verified result |
| --- | --- |
| Planned / completed / errors | 14 / 14 / 0 |
| Distinct initial seeds | Two: 30000 and 30001 |
| Seed 30000 | All seven methods succeed in 83 control steps |
| Seed 30001 | All seven methods succeed in 108 control steps |
| Physical telemetry | 1,337 contiguous steps, all policy motion |
| Learned monitor / above-band events | 175 / 0 |
| Alarms / rewinds / recovery action selections | 0 / 0 / 0 |
| Candidate counts | One candidate in all 175 ordinary action events |
| Minimum threshold minus score | 19.245225542664585 |
| Commands and actual EEF positions versus policy-only | Exactly equal across the seven methods for each seed |
| Sum of reported episode wall times | 498.26411912299994 s, about 8 min 18 s |
| Videos | 14 MP4 files with recognized container headers; not visually reviewed in this audit |

The seven methods repeat the same two starts. This is **not fourteen independent starts** and not a 14-trial estimate of generalization accuracy. No SG-Recover advantage, trained recovery, score-ranking effect, memory benefit or early-abort trade-off was exercised. The useful result is successful nominal model/score/band/adapter integration with identical non-intervention behavior.

## Identity and archive checks

All 118 original inventory entries and 23 runtime-source hashes were recomputed and matched. The archive's 119 original files, including its inventory, remain unchanged. The pipeline summary, episode JSONs, engine results, CSV table and every telemetry row were cross-checked. The runner hash matches its archived source. Artifact identity fields match the selected SG-10 policy, SG-09 scores and the real band:

- Policy: `2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd`.
- Scores: `25aa9df3f3070187b6bf09ce6a448f8f2fe0cad6f20a2f925a65c67e26802b30`.
- Band: `74796f9b1dbe1ce6694e365276bf166bc162884e2e96dcbb05ba187f8d74ad77`.

Runtime settings are demonstration appearance, 20 sampler steps and fp16 sampling. Actual weight/band bytes are external inputs and are not in this supplied archive; their runtime identity fields are checked here, not an independent rehash of absent weights. Calibration/score-training raw reports are still separate evidence-import tasks.

[Independent verification](verification.json), [original summary](20261227T140009851270Z/artifacts/summary.json), [all episode rows](20261227T140009851270Z/artifacts/episodes.csv), [dashboard](20261227T140009851270Z/artifacts/pilot-dashboard.png), [identity](20261227T140009851270Z/artifacts/identity.json), [runtime log](20261227T140009851270Z/pilot.log).

Example videos: [policy, seed 30000](20261227T140009851270Z/artifacts/30000-policy/rollout.mp4), [SG-Recover, seed 30000](20261227T140009851270Z/artifacts/30000-sg_recover/rollout.mp4), [SG-Recover, seed 30001](20261227T140009851270Z/artifacts/30001-sg_recover/rollout.mp4). The SG-labelled videos here still contain no recovery intervention.

## Next experimental step

Run [notebook 17](../../../5_comparison/notebooks/17_can_comparison_ablation.ipynb) with the same four inputs. Its prescribed object/gripper/camera/initial-pose perturbations are the next opportunity to exercise actual alarms and physical recovery; no alarm threshold is changed to manufacture an effect. Inspect its first disturbed blocks for runtime errors, real intervention activation, cumulative accounting and matching initial-state identities. The 175-episode default is an exploratory Can-only comparison, not the full proposal benchmark. Preserve no-alarm, no-checkpoint and unsuccessful runs as outcomes. [Guide](../../../5_comparison/guides/COMPARISON_ABLATION.md).

The reported 8 min 18 s sum concerns the fourteen episodes only. It excludes setup, model loading, plots and scheduling. A previously observed two-hour wait cannot be assigned to a particular cause from these measurements alone.
