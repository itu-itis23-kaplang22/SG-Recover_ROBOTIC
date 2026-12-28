# Square baseline continuation: fresh paired confirmation improved from 0/10 to 10/10

This is the intermediate notebook-18 report from run `20261227T172609426929Z`, saved after policy training and before score fitting/calibration completion. The selected Square policy is step **13,888**, SHA-256 advertised in checkpoint metadata **11378d5761638113de3daa9717df797f836f9c00aa526a64ce64b74455a853f9**. Actual `.pt` bytes are not in this archive and remain in full saved outputs.

| Check | Independently cross-checked report result |
| --- | --- |
| Recorded replay | 5/5 valid starts and successful Square replays |
| Starting policy | Step 1,000, EMA warm start; optimizer not resumed |
| Final/selected policy | Step 13,888; 12,888 applied updates; zero skipped updates |
| Last displayed training elapsed time | 0.951 hours at epoch 36, about 57 minutes; excludes subsequent confirmation/score/calibration stages |
| Live selection | 8/10 on selection starts 43000–43009 |
| Fresh paired confirmation, seeds 44000–44009 | Starting policy 0/10; selected policy 10/10; zero errors/missing pairs |
| Selected fresh success Wilson 95% interval | Approximately 72.2%–100%; not proof of population 100% success |
| Original evidence | 389 files; 388 inventory entries and 31 runtime-source hashes verified |
| Detailed records | 515 periodic training rows, 100 live episode JSON/CSV pairs, 29,179 physical CSV rows verified |
| Images | 107 PNG files |
| Videos in supplied ZIP | **Zero: export-filter defect**, not evidence that raw output videos were deleted |

The ten confirmation starts are disjoint from checkpoint-selection starts. Both starting and selected weights use the same new live settings (demonstration appearance, 20 sampler steps, fp16 sampling); this is not a direct comparison with earlier pilots under different settings. The model was selected on task progress/success, not these fresh confirmation outcomes. The confirmation result qualifies the next pipeline stages but does not establish a Square recovery benefit.

The empirical all-win paired bootstrap interval `[1,1]` in the original analysis is degenerate with only ten identical observed differences. Do not interpret it as certainty of a 100 percentage-point population improvement. The exact McNemar value describes this particular paired comparison; broader generalization remains limited by the small sample and single policy-training seed.

[Verification and checkpoint identity](verification.json), [training summary](artifacts/summary.json), [fresh paired analysis](artifacts/square/confirmation-analysis.json), [checkpoint metadata](artifacts/square/checkpoints.json), [before/after figure](artifacts/square/before-after.png), [training/selection curves](artifacts/square/progress.png), [training rows](artifacts/square/training.csv), [selection rows](artifacts/square/live.csv).

## Export defect and recovery

The generic archive filter required `episode.json` beside a video, while Square records `seed-N.json` (and calibration uses a sibling `episodes/` directory). The original producers write videos to the full run output. This archive omitted them; file existence in the live cloud filesystem cannot be proved from the ZIP alone. No videos are reconstructed or claimed visually reviewed.

The repository's future Square export recognizes these record layouts. For the already running notebook, finish the pipeline, preserve its full output, and use the [standalone export cell](../../guides/SQUARE_REPORT_EXPORT.md) to include all available videos. Do not restart training solely to create another report ZIP.

Square logpZO fitting has started according to the subsequently supplied log, but this earlier archive contains no completed score fit or calibrated Square band. Those outputs require their later report. No Square recovery/ablation/main benchmark is reported here.
