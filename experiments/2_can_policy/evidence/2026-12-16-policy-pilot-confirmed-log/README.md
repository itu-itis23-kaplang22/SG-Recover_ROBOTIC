# Confirmed saved-version pilot failure and recovered Can outcome

The supplied Version #1 console log belongs to run `20261216T182402579445Z`. It differs from the earlier partial interactive-notebook run `20261216T165452021125Z`; the duplicate seed observations must not be combined as independent trials.

## Confirmed outcome

- Both 20-step pose holds and CUDA imports passed.
- Can seeds 21001, 21002 and 21003 each reached 400 physical control steps with no success. Thus the saved-version log establishes 0 successes in three budget-complete Can trials (1,200 control steps total).
- Square policy execution was not reached.
- At approximately 1,237 s, report plotting raised `ValueError: 'yerr' must not contain negative values`. This confirms the independently reproduced Wilson-roundoff plotting defect as the pilot-process failure.
- At approximately 1,242 s, notebook preview raised `TypeError: stat: path should be string, bytes, os.PathLike or integer, not NoneType` in `IPython.display.Video(filename=..., embed=True)`. Papermill stopped the saved notebook at this display cell.
- The original archive cell came after preview, so the automatic pilot-report ZIP was not created by this saved run. This explains why waiting for it was insufficient.

The debugger, optional-robot and pretrained-argument warnings were not the terminating errors. No training/model update occurs in this frozen-policy pilot.

## Recovered evidence and limits

The original log is retained as `saved-version-log.txt`. `observed-progress.csv` extracts the 30 timestamped 40-step progress records; `reconstructed-summary.json` and the plotted Can outcome derive only from that console evidence. The Wilson interval is descriptive and broad for three trials. Video bytes, full per-step JSONL, object trajectories and renderer records were not supplied and cannot be reconstructed from the log.

![Observed Can outcome](observed-can-outcome.png)

## Corrections

The zero-success interval/plot correction is covered by the actual 0/3 renderer regression. Preview now embeds MP4 bytes as HTML instead of invoking the failing Video constructor and catches preview errors. The ZIP cell executes before optional displays so completed measurements are archived first. Notebook-flow tests guard this ordering and the absence of the failing constructor.

A [Square-only follow-up notebook](../../../6_square/notebooks/05_square_only_pilot.ipynb) selects only the three unexecuted Square episodes. It uses the existing training Dataset/output and does not retrain or repeat the completed Can trials. This corrected GPU follow-up has not yet executed. Baseline Can success remains 0/3; longer training or recovery claims require interface/video diagnosis and additional evidence.
