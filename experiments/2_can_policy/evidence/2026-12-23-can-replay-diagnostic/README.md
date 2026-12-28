# Can human-demonstration replay: three successful controls

Notebook 11 run `20261223T170248926159Z` completed on CPU. All three recorded successful fit demonstrations passed the multi-field start checks and succeeded under the modern simulator mapping. No learned policy was loaded or trained.

| Demonstration | Control steps | Replay success | Median recorded EEF error (mm) | Maximum Can rise (cm) |
| --- | ---: | --- | ---: | ---: |
| demo_176 | 133 | Yes | 0.503 | 24.63 |
| demo_152 | 116 | Yes | 0.316 | 23.92 |
| demo_35 | 108 | Yes | 0.489 | 22.39 |

The error above compares actual replay EEF positions with recorded next observations; it is not the instantaneous action-target tracking error. The latter can remain several centimetres while a dynamic controller follows a moving target.

## Evidence

Original files are retained without modification in the run directory. See the [summary](20261223T170248926159Z/artifacts/summary.json), [standalone report](20261223T170248926159Z/artifacts/report.html), [dashboard](20261223T170248926159Z/artifacts/replay-dashboard.png) and [independent verification](verification.json). Each of the three demo folders contains reference/replay MP4s, start/final PNGs, tracking figures, source/modern XML and step-level CSV/JSONL. Inventory hashes and runtime-source hashes were verified; CSV step counts, final success and median EEF errors were independently checked. Videos are preserved; no claim of manual video review is made.

## What this resolves

The tested named-state/action/controller path can execute the recorded commands successfully. A universally broken simulator interface is therefore not supported by these controls. This result is 3/3 human-command replays, not 100% learned-policy success. These are fit demonstrations selected for diagnosis, not a held-out benchmark. Other objects and controller hidden state were not fully reconstructed. Camera pixel differences remain nonzero, so learned visual-domain alignment remains an open question.

## Next work and ownership

1. Gonca: run a frozen-policy comparison from these exact three demonstration starts, with the same named qpos/qvel transfer, rendering and controller. Keep the successful raw-action replay as the control. Use a fixed checkpoint, record its hash, EMA selection, normalization and sampler settings; no training in this comparison.
2. Compare stored-image predictions against predictions on live-rendered matched states. Compare physical position/rotation/gripper errors and inspect action trajectories around reach, closure and lift. Diagnose camera/observation shifts separately from learned action errors and closed-loop drift.
3. Büşra: continue owning the fast Can training workflow. Share the selected checkpoint, checkpoint metadata, training curves and fresh-start confirmation results. Avoid a duplicate Gonca training run. The CPU replay result is useful interface evidence, not a guarantee that training is correctly configured or the selected policy succeeds.
4. After checkpoint selection, freeze the policy and sampler settings before scorer fitting/calibration and final held-out evaluation. Preserve selection-versus-confirmation separation. Keep fit-start diagnostics out of the final headline success rate.

The next comparison is planned, not yet implemented or executed by this report import. Notebook 11 does not need to be rerun to reproduce the same completed control.
