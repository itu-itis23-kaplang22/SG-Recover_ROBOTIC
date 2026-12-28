# Score models: local implementation validation

All 77 local tests passed (Python 3.14, CPU torch 2.16), including eight new score-model tests: padding equal to the verbatim upstream function, both score reductions, a frozen RND target, loss reduction on structured data, seeded construction, bundle round trips and refusal of a different policy, the `engine.Models` adapter, AUROC, and policy/data/split/source identity checks. The new tests skip without torch, so core CI is unaffected. Notebook 09 cells parse, and its embedded code matched the source files when generated.

A CPU smoke run with synthetic data exercised the fitting loop, held-out losses, scoring and figure export. Real-size models have 62.1M (logpZO) and 2 × 66.9M (RND) parameters; one logpZO training step at batch 128 took 4.2 s on CPU.

Not established here: GPU runtime, real policy features, fitted score quality, calibration or failure-detection accuracy. Those need [notebook 09](../../../../experiments/3_scores/notebooks/09_fit_score_models.ipynb) on Kaggle and later live rollouts. Details: [summary.json](summary.json), [score models](../../../../experiments/3_scores/guides/SCORE_MODELS.md).
