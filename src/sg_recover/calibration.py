"""One-sided split functional conformal calibration on successful rollouts."""

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Band:
    mean: np.ndarray
    scale: np.ndarray
    quantile: float
    alpha: float

    def __post_init__(self):
        if (self.mean.ndim != 1 or self.scale.shape != self.mean.shape
                or not len(self.mean) or not np.isfinite(self.mean).all()
                or not np.isfinite(self.scale).all() or (self.scale <= 0).any()
                or not 0 < self.alpha < 1 or math.isnan(self.quantile)):
            raise ValueError("Invalid conformal band")

    def at(self, phase: int) -> tuple[float, float]:
        # Never silently extrapolate the calibrated task horizon.
        if not 0 <= phase < len(self.mean):
            raise IndexError(f"Task phase {phase} outside calibrated horizon")
        return float(self.mean[phase]), float(self.mean[phase] + self.quantile * self.scale[phase])

    def save(self, path: str | Path):
        np.savez(path, mean=self.mean, scale=self.scale,
                 quantile=self.quantile, alpha=self.alpha)

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['mean'], data['scale'], float(data['quantile']), float(data['alpha']))


def fit_band(shape_curves, calibration_curves, alpha=0.05, scale_floor=1e-6):
    """Rows are independent successful rollouts; columns are task phases.

    Shape and quantile sets must be disjoint, on the same fixed phase grid.
    Callers must supply a prespecified alignment for variable-length rollouts.
    The finite-sample rank is ceil((n+1)*(1-alpha)); rank n+1 means infinity.
    The guarantee requires exchangeability with future successful policy runs.
    """
    shape = np.asarray(shape_curves, dtype=float)
    cal = np.asarray(calibration_curves, dtype=float)
    if (shape.ndim != 2 or cal.ndim != 2 or shape.shape[0] < 2
            or cal.shape[0] < 1 or shape.shape[1] != cal.shape[1]
            or shape.shape[1] == 0 or not np.isfinite(shape).all()
            or not np.isfinite(cal).all() or not 0 < alpha < 1
            or not np.isfinite(scale_floor) or scale_floor <= 0):
        raise ValueError("Expected finite, aligned, disjoint rollout matrices and valid alpha")
    mean = shape.mean(axis=0)
    scale = np.maximum(shape.std(axis=0, ddof=1), scale_floor)
    excess = ((cal - mean) / scale).max(axis=1)
    rank = math.ceil((len(cal) + 1) * (1 - alpha))
    quantile = float(np.sort(excess)[rank - 1]) if rank <= len(cal) else math.inf
    return Band(mean, scale, quantile, alpha)


def fit_running_band(shape_curves, calibration_curves, *, replans, execute, alpha=0.05,
                     minimum_active=20, scale_floor=1e-6):
    """Band for successful rollouts that end at different times; nothing is padded.

    Each curve holds one score per replan until its rollout succeeded. Mean and
    scale at a replan use the shape rollouts still running there. Once fewer
    than ``minimum_active`` are left, the last supported values are held.
    A calibration rollout contributes its largest excess over its OWN replans.
    A future successful rollout is judged the same way, so split-conformal
    coverage holds for any mean and scale fixed by the shape rollouts.

    Returns the band per control step (``replans * execute`` values, which the
    engine indexes by task phase) and the number of replans with enough support.
    """
    shape = [np.asarray(c, dtype=float) for c in shape_curves]
    cal = [np.asarray(c, dtype=float) for c in calibration_curves]
    if not cal or not 0 < alpha < 1 or not np.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError('Expected calibration rollouts, a valid alpha and a positive scale floor')
    if min(replans, execute) < 1 or minimum_active < 2:
        raise ValueError('Expected a positive horizon and at least two active rollouts')
    if any(c.ndim != 1 or not 0 < len(c) <= replans or not np.isfinite(c).all() for c in shape+cal):
        raise ValueError('Expected finite, non-empty curves no longer than the horizon')
    if len(shape) < minimum_active:
        raise ValueError('Fewer shape rollouts than minimum_active')
    mean, scale, supported = np.empty(replans), np.empty(replans), 0
    for index in range(replans):
        active = [c[index] for c in shape if len(c) > index]
        if len(active) >= minimum_active:
            supported = index+1
            mean[index], scale[index] = np.mean(active), max(np.std(active, ddof=1), scale_floor)
        else:
            mean[index], scale[index] = mean[index-1], scale[index-1]
    excess = [float(((c-mean[:len(c)])/scale[:len(c)]).max()) for c in cal]
    rank = math.ceil((len(cal)+1)*(1-alpha))
    quantile = sorted(excess)[rank-1] if rank <= len(cal) else math.inf
    return Band(np.repeat(mean, execute), np.repeat(scale, execute), quantile, alpha), supported


def first_alarm(band, curve, execute):
    """Replan index of the first score above the band, or None."""
    for index, score in enumerate(curve):
        if score > band.at(index*execute)[1]:
            return index
    return None
