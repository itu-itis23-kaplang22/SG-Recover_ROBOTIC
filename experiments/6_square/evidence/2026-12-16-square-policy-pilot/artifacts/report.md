# Closed-loop policy pilot

Modern robosuite execution only. No score-guided recovery, calibration or main benchmark is run.

| Task | Successful / completed | Planned | Wilson 95% interval |
|---|---:|---:|---|
| square | 0 / 3 | 3 | 0.000–0.561 |

Errors are recorded separately and are not silently counted as completed episodes. A partial run cannot support the planned success estimate.
Only three seeds per task are used by default. The intervals are broad and scene equivalence to the legacy source is unverified.
Training data images, live frames and per-step records are retained for interface diagnosis. Policy weights are frozen.

See summary.json, runtime.json, verified-artifacts.json, controller/renderer records, per-step JSONL, plans.json and episode videos.

![Pilot dashboard](pilot-dashboard.png)
![square-21001](square-21001/square-final.png)
![square-21002](square-21002/square-final.png)
![square-21003](square-21003/square-final.png)
