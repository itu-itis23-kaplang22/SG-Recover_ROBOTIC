import unittest

import numpy as np

from sg_recover.calibration import Band
from sg_recover.engine import Config, Method, run_episode
from sg_recover.gripper_release import ReleasingRecoveryEnvironment
from sg_recover.live_recovery import LiveRecoveryEnvironment
from sg_recover.training_data import encode_actions
from test_disturbances import FakeScene

BOUNDS = [[-1, -1, .5], [1, 1, 2]]


class FingerScene(FakeScene):
    """Fingers follow the command, but stop at ``can`` when something is between them."""
    def __init__(self, can=0.):
        super().__init__(); self.can = can; self.width = .08
    def step(self, action):
        self.width = float(np.clip(self.width-.01*np.sign(action[6]), self.can, .08)); return super().step(action)
    def observe(self):
        return dict(super().observe(), robot0_gripper_qpos=np.array([self.width/2, -self.width/2]))


class Models:
    """Always closes the gripper; the third check raises an alarm."""
    def __init__(self): self.calls = 0
    def detect(self, observation): self.calls += 1; return 2. if self.calls == 3 else 0.
    def sample(self, observation, count, rng): return np.tile(encode_actions([.1, 0, 1., 0, 0, 0, 1.]), (count, 16, 1))
    def score(self, observation, chunks): return np.zeros(len(chunks))


def run(adapter_class, scene, method=Method.BLIND):
    def factory(seed, condition): scene.reset(); return scene
    adapter = adapter_class(factory, lambda x: x, bounds=BOUNDS, budget=80)
    result = run_episode(adapter, Models(), Band(np.zeros(80), np.ones(80), 1., .05), method, 1, config=Config(budget=80))
    return adapter, result, [a[6] for a in scene.commands]


class GripperReleaseTests(unittest.TestCase):
    def test_empty_gripper_opens_during_the_rewind_only(self):
        adapter, result, gripper = run(ReleasingRecoveryEnvironment, FingerScene())
        self.assertEqual((result.rewinds, result.rewind_steps, adapter.releases), (1, 30, 1))
        self.assertEqual(gripper, [1.]*16+[-1.]*30+[1.]*34)

    def test_held_object_is_never_released(self):
        adapter, _, gripper = run(ReleasingRecoveryEnvironment, FingerScene(can=.05))
        self.assertEqual((adapter.releases, set(gripper)), (0, {1.}))

    def test_only_the_gripper_command_of_the_rewind_changes(self):
        old, new = FingerScene(), FingerScene()
        _, a, _ = run(LiveRecoveryEnvironment, old); _, b, _ = run(ReleasingRecoveryEnvironment, new)
        self.assertEqual((a.steps, a.rewinds, a.alarms), (b.steps, b.rewinds, b.alarms))
        np.testing.assert_allclose([c[:6] for c in old.commands], [c[:6] for c in new.commands])
        self.assertEqual({c[6] for c in old.commands}, {1.})

    def test_policy_without_rewind_is_identical(self):
        old, new = FingerScene(), FingerScene()
        run(LiveRecoveryEnvironment, old, Method.POLICY); run(ReleasingRecoveryEnvironment, new, Method.POLICY)
        np.testing.assert_array_equal(old.commands, new.commands)


if __name__ == '__main__': unittest.main()
