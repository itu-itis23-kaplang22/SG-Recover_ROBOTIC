# Training readiness and dataset-size inspection

**Dataset contents have not been downloaded and model training has not started.**

- Estimated overall progress: 20%, a scope estimate rather than an exact metric.
- Inspected C: free space: approximately 6.17 GB.
- Torch was absent from the Linux simulator environment.
- The official image archive is 84,754,919,326 bytes; it was not downloaded in full.
- Central-directory inspection transferred only 3,998 bytes.
- Required Can/Square PH absolute-action files total 4,614,124,784 uncompressed bytes and 1,066,449,179 compressed member bytes.
- ZIP CRC-32 and sizes are metadata, not dataset-content or SHA-256 verification.

Evidence: [official archive index](official-archive-index.json), [inspection output](archive-inspection.log), [training plan](../../docs/TRAINING_READINESS.md), and [core/metadata test output](core-and-metadata-tests/tests.log).

The local free-space budget is insufficient once CUDA/PyTorch, caches and checkpoints are included. Choose adequate storage or the proposed Kaggle workflow before large downloads. Four tests verify transfer caps and refusal to consume a full response when the server ignores Range.
