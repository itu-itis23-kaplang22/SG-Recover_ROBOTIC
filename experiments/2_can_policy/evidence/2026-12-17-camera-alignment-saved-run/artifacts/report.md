# Closed-loop policy pilot

Modern robosuite execution only. No score-guided recovery, calibration or main benchmark is run.

| Task | Successful / completed | Planned | Wilson 95% interval |
|---|---:|---:|---|
| can | 0 / 1 | 1 | 0.000–0.793 |
| square | 0 / 1 | 1 | 0.000–0.793 |

Errors are recorded separately and are not silently counted as completed episodes. A partial run cannot support the planned success estimate.
This run plans 1 seed(s) per task. The intervals are broad and scene equivalence to the legacy source is unverified.
Training data images, live frames and per-step records are retained for interface diagnosis. Policy weights are frozen.

See summary.json, runtime.json, verified-artifacts.json, controller/renderer records, per-step JSONL, plans.json and episode videos.

![Pilot dashboard](pilot-dashboard.png)
![can-21001](can-21001/can-final.png)
![square-21001](square-21001/square-final.png)
