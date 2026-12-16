"""Paired binary outcome analysis, independent of scipy."""

import math
import numpy as np


def binary(values):
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) == 0 or not np.isin(arr, [0, 1]).all():
        raise ValueError('Expected nonempty binary outcomes')
    return arr.astype(float)


def wilson(values, z=1.959963984540054):
    arr = binary(values)
    n, p = len(arr), arr.mean()
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    # Floating-point cancellation can put the 0/n lower bound slightly above
    # zero (e.g. 5.55e-17 for n=3), making plotting distances negative.
    return float(max(0, min(p, center-half))), float(min(1, max(p, center+half)))


def paired(a, b, bootstrap=10000, seed=20261215):
    a, b = binary(a), binary(b)
    if a.shape != b.shape or bootstrap < 1:
        raise ValueError('Matched episodes and positive bootstrap count required')
    delta = a-b
    rng = np.random.default_rng(seed)
    # Bound memory consumption for full multi-condition analyses.
    estimates = []
    for offset in range(0, bootstrap, 256):
        indices = rng.integers(len(a), size=(min(256, bootstrap-offset), len(a)))
        estimates.extend(delta[indices].mean(axis=1))
    wins = int(((a == 1) & (b == 0)).sum())
    losses = int(((a == 0) & (b == 1)).sum())
    n = wins + losses
    pvalue = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n) if n else 1.
    return dict(difference=float(delta.mean()), ci95=np.quantile(estimates, [.025, .975]).tolist(),
                wins=wins, losses=losses, mcnemar_exact_p=pvalue)


def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('P-values must be finite and between zero and one')
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    previous = 0.
    for i, index in enumerate(order):
        previous = max(previous, min(1., (len(values)-i)*values[index]))
        adjusted[index] = previous
    return adjusted.tolist()
