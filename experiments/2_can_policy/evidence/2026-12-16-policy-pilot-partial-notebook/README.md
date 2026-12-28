# Partial saved policy-pilot notebook

The owner supplied `sg-05.ipynb`, retained byte-for-byte as `executed-notebook.ipynb`. `inventory.json` records the original digest and derived saved-output record. Run path in the exported stream: `20261216T165452021125Z`.

## What the file establishes

- Training input/artifact paths were found, CUDA imports passed and both separate 20-step simulator pose holds passed.
- The Can policy loaded and ran closed-loop episodes.
- Seeds 21001 and 21002 each reached 400 steps and terminated without task success: two completed observed episodes, zero successes.
- Seed 21003 is logged only through step 120. Its outcome and all Square outcomes are absent from this export.
- The pilot cell's saved execution count is null and its stream is partial. No final pilot return code, summary or terminal traceback is present.
- A later download cell, execution count 1, raised the report-not-accessible error in a different/current session. That message is not evidence of the original pilot process's failure cause.

These observations are not a complete six-episode evaluation. They do not establish whether later pilot artifacts are available in the failed saved version, nor whether its final failure was a Python exception, kernel/session interruption or another cause. Direct desktop log access was attempted but the local computer-use runtime could not initialize; no cloud log was read through it.

## Independently reproduced report defect

The original Wilson calculation returns approximately 5.55e-17 rather than exact zero for the lower bound at 0/3 outcomes. The plotting code subtracts that lower bound from the observed zero rate, producing a tiny negative error-bar distance rejected by Matplotlib. This is an independently confirmed defect, not a confirmed terminal error for this incomplete notebook.

Corrected Wilson roundoff so the interval contains the observed proportion, and defensively clamp plotted distances to nonnegative values. Moved report rendering into a CPU-only module so it can be regenerated from preserved episode files without loading models or running episodes again. A regression test runs the actual CSV/PNG/SVG/Markdown renderer with three zero-success fixture episodes. Fixture checks are not reported as observed policy outcomes.

The saved Version #1 log tail and existing episode/video artifacts are needed to diagnose the actual failure and recover the measured results. No new GPU pilot or retraining was launched during this inspection.
