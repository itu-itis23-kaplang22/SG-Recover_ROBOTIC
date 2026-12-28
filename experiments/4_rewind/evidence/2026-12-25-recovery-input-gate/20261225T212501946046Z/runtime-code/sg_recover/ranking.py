"""Frozen-score action selection; no updates from failed attempts."""

import numpy as np


def standardize(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scores and distances must be finite")
    deviation = values.std()
    return (values - values.mean()) / deviation if deviation > 1e-12 else np.zeros_like(values)


def choose(chunks, scores, mode, rng, failed_chunks=(), penalty=1.0):
    chunks = np.asarray(chunks, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if (chunks.ndim != 3 or min(chunks.shape) < 1
            or scores.shape != (len(chunks),) or not np.isfinite(chunks).all()
            or not np.isfinite(scores).all() or not np.isfinite(penalty) or penalty < 0):
        raise ValueError("Expected K x H x action_dim candidates and K finite scores")
    if mode == 'random':
        return int(rng.integers(len(chunks)))
    if mode == 'blind':
        return 0
    if mode not in ('rank', 'failure_aware'):
        raise ValueError(f"Unknown selection mode: {mode}")
    objective = standardize(scores)
    if mode == 'failure_aware' and len(failed_chunks):
        failed = np.asarray(failed_chunks, dtype=float)
        if failed.ndim != 3 or failed.shape[1:] != chunks.shape[1:] or not np.isfinite(failed).all():
            raise ValueError("Failed chunks must use the same normalized action representation")
        distances = np.linalg.norm((chunks[:, None] - failed[None]).reshape(len(chunks), len(failed), -1), axis=2)
        objective = objective - penalty * standardize(distances.min(axis=1))
    return int(np.argmin(objective))
