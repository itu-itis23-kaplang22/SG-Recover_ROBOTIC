# Decision 0007: reopen Square and prepare remaining parameter experiments

Status: owner-directed implementation, execution/results pending.

The project owner explicitly requested continued experimental work before report preparation, including the second task and the proposal's remaining parameter ablations. The earlier contributor's Can-only recommendation is therefore a historical recommendation, not a current instruction to omit Square. Working Can results and the running notebook 17 remain unchanged.

Prepare Square as a separate gated pipeline from verified SG-04 Square weights. Require Square-specific demonstration replay, training, fresh confirmation, score fitting and 100/100 successful calibration; never reuse Can scores/band. Model success, pipeline completion and the eventual Square recovery benchmark are separate gates. Existing models and failed attempts remain preserved.

Prepare independent Can K/lambda/minimum-checkpoint-age/abort ablations using fresh seeds, plus an optional fresh-seed 50-start larger Can grid. Keep both plans independent of the already running exploratory comparison. Prespecify settings and denominators before each run. Available GPU slots/quota and measured runtime determine concurrency; do not promise all planned episodes finish before the deadline.

This decision restores the intent to address the original two-task scope. It does not claim Square is solved, does not lock an unvalidated two-task benchmark, and does not convert prepared notebooks into completed results. [Square workflow](../../experiments/6_square/guides/SQUARE_PIPELINE.md), [remaining Can experiments](../../experiments/5_comparison/guides/EXTENDED_EXPERIMENTS.md).
