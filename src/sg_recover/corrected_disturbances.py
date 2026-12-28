"""Can disturbances corrected so that each one really acts on the task (decision 0009).

``disturbances.py`` stays unchanged: notebooks 16, 17 and 19 embed exact copies.
Two rules differ from it:

- Object displacement happens at step 24, before the grasp. At step 48 the can
  is usually held, and moving it then pushes it into a finger, which throws it.
  If the can is already held at step 24, nothing is moved and this is recorded.
- The gripper fault starts at the first step from 48 on at which the can is
  held, and lasts eight steps. Four steps are too short to open the gripper.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .disturbances import DisturbedCanScene, ProbeDisturbances


@dataclass(frozen=True)
class CorrectedDisturbances:
    object_onset: int = 24
    gripper_earliest: int = 48
    gripper_duration: int = 8
    object_translation: tuple = (0., .04, 0.)
    initial_translation: tuple = (.04, 0., 0.)
    camera_up: float = .10
    object_xy_low: tuple = (-.4, -.7)
    object_xy_high: tuple = (.5, .4)

    def __post_init__(self):
        if not isinstance(self.object_onset, int) or self.object_onset < 0:
            raise ValueError('Nonnegative object onset required')
        ProbeDisturbances(onset=self.gripper_earliest, gripper_duration=self.gripper_duration, object_translation=self.object_translation,
                          initial_translation=self.initial_translation, camera_up=self.camera_up,
                          object_xy_low=self.object_xy_low, object_xy_high=self.object_xy_high)  # same checks as before


class CorrectedCanScene(DisturbedCanScene):
    """Same event clock as ``DisturbedCanScene``: every physical step counts, rewinds included, and each event happens once."""

    def __init__(self, scene, condition, config=None):
        super().__init__(scene, condition, config or CorrectedDisturbances())

    def reset(self):
        self.fault_start = None
        return super().reset()

    def step(self, action):
        if not self.initialized: raise RuntimeError('Reset the scene once before stepping')
        requested = np.asarray(action, dtype=float)
        if requested.shape != (7,) or not np.isfinite(requested).all(): raise ValueError('Finite physical 7D command required')
        applied, config = requested.copy(), self.config
        if self.condition == 'object_displacement' and not self.fired and self.steps == config.object_onset:
            self.fired = True
            if self.scene.grasped():
                self.events.append(dict(kind='object_displacement_skipped_can_held', cumulative_step=self.steps))
            else:
                self._move_can(np.asarray(config.object_translation), 'one_time_object_displacement')
        if self.condition == 'gripper_open':
            held = self.scene.grasped()
            if self.fault_start is None and self.steps >= config.gripper_earliest and held:
                self.fault_start = self.steps
                self.events.append(dict(kind='gripper_fault_begin', cumulative_step=self.steps))
            if self.fault_start is not None:
                elapsed = self.steps-self.fault_start
                if elapsed < config.gripper_duration: applied[6] = -1.
                elif elapsed == config.gripper_duration:
                    self.events.append(dict(kind='gripper_fault_end', cumulative_step=self.steps, can_still_held=held))
        result = self.scene.step(applied)
        self.last_requested, self.last_applied = requested.copy(), applied.copy(); self.steps += 1
        return result

    def applied_events(self):
        """Events that changed the episode; a skipped displacement is not one."""
        return [event for event in self.events if not event['kind'].endswith('_skipped_can_held')]

    def specification(self):
        return dict(condition=self.condition, config=asdict(self.config), clock='cumulative physical control steps; zero based',
                    object_rule='moved once at object_onset, skipped if the can is held',
                    gripper_rule='opens once, at the first step from gripper_earliest on with the can held',
                    initial_shift_outside_training_distribution_verified=False)
