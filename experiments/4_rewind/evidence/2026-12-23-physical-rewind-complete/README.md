# Physical robot-only rewind: component probe passed

Notebook 14 run `20261223T211729473826Z` completed with `passed_component_probe` and process return code 0. This is measured simulator/control integration progress independent of learned-policy quality. No model training, learned policy, real failure score or fitted conformal band was used.

| Check | Measured result |
| --- | --- |
| Physical motion probe | 70 cumulative control steps |
| Robot-only lift/traverse/return | 30 physical control steps |
| Final position error against original checkpoint | 0.00010647994088345362 m, approximately 0.106 mm |
| Configured component return threshold | 1 cm; passed |
| Gripper command during physical probe | -1 throughout; current open command preserved |
| Scripted-alarm engine probe | 80 cumulative steps, one alarm, one rewind |
| Rewind charged inside the engine budget | 30 of the same 80 steps |
| Alarm/rewind and first subsequent monitor | Step 16 to step 46; task phase returned to 0 |
| Engine termination | Budget, not task success |

The first probe commands a 3 cm lateral motion, a 5 cm lift/traverse/return and settling. The final return error was independently recomputed from the final actual EEF position and the last double-precision rewind target. The later hold commands use float32 action conversion, so they are not the exact double-precision reference. Robot and Can CSV values match all 70 JSONL telemetry rows. Rows 21–50 are the 30 rewind steps. Observed Can displacement from the first logged step stayed below 0.060 mm; this is a descriptive nominal-scene observation, not a universal claim that physical rewind cannot move objects.

The second probe uses the actual recovery engine and adapter with a deliberately scripted third-monitor alarm, constant test band, identity scaling and a hold-action generator. Its counters and monitor/rewind events agree with one 30-step rewind inside an 80-step budget. Per-step physical telemetry/video is retained for the first probe; the second has engine events/counters, not a second complete per-step/video record.

## Evidence and verification

[Original summary](20261223T211729473826Z/artifacts/summary.json), [motion traces](20261223T211729473826Z/artifacts/rewind-traces.png), [physical video](20261223T211729473826Z/artifacts/physical-rewind.mp4), [engine events](20261223T211729473826Z/artifacts/scripted-engine-result.json), [independent verification](verification.json).

All 32 inventory entries and 14 runtime-source hashes were verified. All 33 original archived files are preserved unchanged, including the inventory, source, package/setup logs, one MP4, three PNGs, one SVG, physical CSV/JSONL and engine event JSON.

## Meaning and limits

This verifies that the adapter can physically return the hand and charge rewind motion to the cumulative execution budget in one nominal test. `success: false` in the engine result means the Can manipulation task was not completed; the deliberately separate component result passed. No trained policy, learned alarm, real CP calibration, candidate ranking, held-object rewind, disturbance schedule or recovery success benchmark was evaluated. The scripted alarm must never be presented as a learned detector outcome. The path and workspace envelope are not a collision-free motion guarantee.

The earlier local validation note reported a missing-dependency blocker. This independently supplied Kaggle run now supersedes that pending-physics statement for this component workflow. It does not supersede the outstanding learned-policy integration and experiment gates.

## Next

Inspect notebook 13's paired appearance report before choosing a policy intervention. In parallel, this validated adapter can support later real frozen-policy/score/band wiring and disturbance tests once the required trained/calibrated artifacts exist. Keep Büşra's training ownership separate. [Parallel workflow guide](../../../2_can_policy/guides/PARALLEL_NOTEBOOKS.md).
