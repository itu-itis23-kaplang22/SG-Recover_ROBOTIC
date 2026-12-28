# Frozen Can model versus matched successful human demonstrations

Run `20261223T184726744729Z` completed notebook 12. The frozen 278,006,344-parameter step-3,500 EMA policy loaded in the isolated Python 3.12 / Torch 2.6 GPU runtime and all planned diagnostic phases completed. No training was performed.

## Main findings

- Reference human commands: **3/3 successful** from matched starts.
- Frozen learned policy: **0/3 successful**, **0/3 grasped**, all three episodes completed 400 steps / 50 plans from matched starts.
- All **864 offline action-error rows** were present. Position/rotation/gripper metrics were independently recomputed from raw prediction/reference arrays; maximum numerical discrepancy across these quantities was below 7.3e-6 (mixed metric units, not a physical tolerance).
- The nine frame pairs, three input interventions and two sampler grids isolate small-input sensitivity on fit demonstrations. They do not establish a held-out success rate or a unique failure cause.

| Input condition | Sampler steps | Mean executed position error (cm) | Mean executed rotation error (degrees) | Gripper sign accuracy |
| --- | ---: | ---: | ---: | ---: |
| live_all | 20 | 3.812 | 6.224 | 97.22% |
| live_rgb | 20 | 3.812 | 6.224 | 97.22% |
| stored | 20 | 3.329 | 5.879 | 97.22% |
| live_all | 100 | 3.911 | 6.424 | 97.22% |
| live_rgb | 100 | 3.911 | 6.424 | 97.22% |
| stored | 100 | 3.410 | 6.076 | 97.22% |

Each table entry averages 72 executed-horizon action rows from nine overlapping windows across three fit demonstrations; the rows are not 72 independent episodes. One paired noise draw was used per frame/grid. Gripper sign agreement against recorded actions is not measured physical grasp success.

At the deployment grid of 100 steps, changing stored images to matched live RGB increases mean position error by **0.501 cm / 14.68%** (3.410 to 3.911 cm). Live-all and live-RGB results are nearly identical, consistent with the small measured low-dimensional start differences. The 20-step grid has slightly smaller offline average errors on this tiny panel; no 20-step live rollout was run, so this does not establish better deployment success.

| Demonstration | Policy control steps | Grasped | Minimum EEF-to-Can distance (cm) | Maximum Can rise (mm) |
| --- | ---: | --- | ---: | ---: |
| demo_176 | 400 | No | 3.808 | 0.717 |
| demo_152 | 400 | No | 8.329 | 0.064 |
| demo_35 | 400 | No | 1.814 | 5.022 |

The arm approaches the object in these traces but no grasp-contact flag is recorded. The reach metric is distance to the Can body position, not a finger clearance or a proof of correct grasp alignment. Millimetre-scale Can motion is not successful lifting. Timestamp-aligned errors against the demonstration become descriptive after the learned trajectory diverges.

## Evidence and integrity

[Original summary](20261223T184726744729Z/artifacts/summary.json), [HTML report](20261223T184726744729Z/artifacts/report.html), [comparison figure](20261223T184726744729Z/artifacts/offline-comparison.png), [checkpoint provenance](20261223T184726744729Z/artifacts/checkpoint-provenance.json), [independent verification](verification.json).

All 225 inventory entries and 11 runtime-source hashes were verified. All 1,200 policy telemetry rows were checked for counts and success/grasp flags. Preserved original artifacts include nine MP4s (three stored references, three command replays, three learned-policy rollouts), 28 PNGs, seven SVGs, 18 NPZs and 54 NPYs. Videos are retained; no manual video-review claim is made. Runtime source hashes are preserved so this report remains tied to the executed implementation even if the development branch is later rebased.

Checkpoint SHA-256: `da151b03703763f29bff407b246b52c8750fa7a232c076b25310d86812f71595`, 1,112,201,791 bytes. Actual weights remain in the saved notebook-08 output; no weights are included in this report or Git.

## Next decision

Run a controlled **current appearance versus recorded floor/wall/light appearance** comparison while keeping this checkpoint, camera poses, dynamics, named starts, action conversion, precision, sampler and policy noise seeds fixed. Verify that only intended visual fields change and check action-replay physics/trajectories rather than assuming dynamics equivalence. Preserve this completed run as the current-appearance baseline, and compare both conditions within one identified runtime for a paired test. Report per-camera pixel differences, per-frame action errors and matched live outcomes. Texture matching alone does not restore every legacy visual difference (including robot/object assets), and improved colors do not guarantee successful manipulation.

Büşra owns controlled Can training and its T4 smoke result; avoid a duplicate training run. Once a policy demonstrates manipulation capability, select/freeze a checkpoint, fit the scores, collect separate successful calibration rollouts and integrate/evaluate the real recovery loop. See the [proposal audit](../../../../docs/history/PROPOSAL_PROGRESS_AUDIT.md) for the full remaining scope.
