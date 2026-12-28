# Kaggle Dataset and simulator validation

The user supplied the saved Kaggle result archive for run `20261216T100455246738Z`. Its 22 files were inspected and imported without modifying the original evidence. `inventory.json` records their SHA-256 hashes and the source archive digest.

- Dataset integrity checks passed for Can and Square, each with 160 fit and 40 validation trajectories.
- Both simulator tasks completed 100 absolute-pose hold steps and passed the camera/state checks.
- Maximum reported end-effector drift was approximately 5.71e-8 m for each task.
- The simulator process exited successfully. Exact versions, renderer, controller settings, images and logs are retained.

This verifies a modern simulator setup and mounted file consistency. The Dataset digests are compared against the preparation manifest, not an independent upstream reference. No policy was trained, no manipulation benchmark was run, and legacy training compatibility remains unverified.

Next: verify policy observation/action adapters and legacy compatibility, then execute a short single-GPU training and checkpoint-resume pilot before full training.
