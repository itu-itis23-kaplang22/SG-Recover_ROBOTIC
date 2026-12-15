"""Robot-only absolute-pose path. Never restore a simulator snapshot."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    quaternion: np.ndarray  # xyzw, expressed in the controller's absolute frame
    gripper: float

    def __post_init__(self):
        pos = np.array(self.position, dtype=float, copy=True)
        quat = np.array(self.quaternion, dtype=float, copy=True)
        if (pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all()
                or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-12
                or not np.isfinite(self.gripper)):
            raise ValueError("Invalid end-effector pose")
        quat /= np.linalg.norm(quat)
        pos.flags.writeable = quat.flags.writeable = False
        object.__setattr__(self, 'position', pos)
        object.__setattr__(self, 'quaternion', quat)


def slerp(a, b, fraction):
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    dot = np.clip(dot, -1, 1)
    if dot > .9995:
        q = a + fraction * (b - a)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - fraction) * theta) * a + np.sin(fraction * theta) * b) / np.sin(theta)


def rewind_path(current, checkpoint, lift=.05, steps_per_leg=10):
    """Lift, traverse above checkpoint, descend. Preserve CURRENT gripper.

    This is a geometric command path, not a collision-free motion planner.
    Workspace limits and pose-to-controller conversion belong to the adapter.
    Every yielded pose must consume one actual control step, even if truncated.
    """
    if not np.isfinite(lift) or lift <= 0 or steps_per_leg < 1:
        raise ValueError("Positive lift and steps_per_leg required")
    z = max(current.position[2], checkpoint.position[2]) + lift
    up = current.position.copy(); up[2] = z
    across = checkpoint.position.copy(); across[2] = z
    start_pos, start_q = current.position, current.quaternion
    for end_pos, end_q in ((up, start_q), (across, checkpoint.quaternion),
                           (checkpoint.position, checkpoint.quaternion)):
        for fraction in np.linspace(0, 1, steps_per_leg + 1)[1:]:
            yield Pose(start_pos + fraction * (end_pos - start_pos),
                       slerp(start_q, end_q, fraction), current.gripper)
        start_pos, start_q = end_pos, end_q
