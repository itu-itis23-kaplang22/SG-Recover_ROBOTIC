# Corrected camera-alignment pilot: executed evidence

Run `20261217T192350758425Z`, exported by the owner as `sg-06 (1).ipynb`. The unchanged executed notebook is preserved here with its five embedded PNG figures, two embedded MP4 clips and displayed summary. `inventory.json` records SHA-256 identities. This is a notebook-derived archive, not the complete original output directory.

| Task | Seed | Outcome | Control steps | Plans | Inference seconds | Episode wall seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Can | 21001 | Unsuccessful | 400 | 50 | 267.49 | 368.99 |
| Square | 21001 | Unsuccessful | 400 | 50 | 256.76 | 332.71 |

Both episodes completed, with zero reward and no notebook cell errors. The displayed run status is `completed_pilot`, not a successful manipulation result. The report ZIP was created before preview; its displayed size is approximately 1.08 MB. One trial per task cannot characterize general success probability. Do not pool the two tasks or treat repeated earlier seeds as independent samples.

## What changed and what remains unresolved

The executed source includes the explicit OpenGL raw image convention and one row reversal before the policy receives live RGB. Stored training images remain unchanged. Thus the previous row-convention defect was corrected in this run, but correction did not produce success in these two trials. This does not establish exact legacy/modern scene equivalence or prove training insufficiency as the remaining cause.

Sparse inspection of nine frames across each silent 20.05-second clip shows no Can transfer. In Square the gripper approaches and contacts the nut area, then moves around the peg region without completing placement. The 84-pixel camera resolution and sparse review do not establish a stable grasp, contact forces or the exact first failure step.

## Contents and limits

- [executed-notebook.ipynb](executed-notebook.ipynb): byte-for-byte original export, all five code cells executed.
- [displayed-summary.json](displayed-summary.json): extracted displayed run summary.
- [can-21001.mp4](can-21001.mp4), [square-21001.mp4](square-21001.mp4): unmodified decoded embedded video bytes.
- `figure-01.png` through `figure-05.png`: unmodified decoded embedded image bytes.
- [inventory.json](inventory.json): original notebook and extracted artifact hashes.

The notebook export does not supply all per-step actions, predicted chunks, runtime manifests or checkpoint bytes. Import the separate original report ZIP when supplied to analyze tracking and gripper behavior. Do not retrain or repeat these rollouts merely to reconstruct already-saved evidence.

## Next decision

Follow the [baseline diagnosis plan](../../guides/BASELINE_DIAGNOSIS.md): test frozen predictions on recorded held-out observations, compare physical errors with simple controls, audit the simulator interface, and then choose between a targeted interface correction and measured training continuation. Score fitting, calibration and recovery comparisons remain gated on baseline capability.
