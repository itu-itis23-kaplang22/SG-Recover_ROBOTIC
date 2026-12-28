# Real simulator setup check

**No trained policy. This is not a manipulation success benchmark.**

| Task | Status | Control steps | Max hold drift (m) |
|---|---|---:|---:|
| can | passed | 100 | 0.0000 |
| square | passed | 100 | 0.0000 |

See manifest.json for exact controller configuration, package versions and errors.
Camera PNGs are flipped vertically for display; policy preprocessing is not validated here.
This modern simulator is not yet validated against the legacy FAIL-Detect data/model stack.

## can

![can-agentview-step-001.png](can-agentview-step-001.png)
![can-robot0_eye_in_hand-step-001.png](can-robot0_eye_in_hand-step-001.png)
![can-agentview-step-100.png](can-agentview-step-100.png)
![can-robot0_eye_in_hand-step-100.png](can-robot0_eye_in_hand-step-100.png)

## square

![square-agentview-step-001.png](square-agentview-step-001.png)
![square-robot0_eye_in_hand-step-001.png](square-robot0_eye_in_hand-step-001.png)
![square-agentview-step-100.png](square-agentview-step-100.png)
![square-robot0_eye_in_hand-step-100.png](square-robot0_eye_in_hand-step-100.png)
