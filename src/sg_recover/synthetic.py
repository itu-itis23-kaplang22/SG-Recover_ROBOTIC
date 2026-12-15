"""Small contract fixture. NOT Can/Square, MuJoCo, RND or logpZO."""

import numpy as np
from .rewind import Pose


class SyntheticEnvironment:
    def reset(self, seed, condition):
        self.rng = np.random.default_rng(seed)
        self.condition = condition
        self.robot = np.array([0., 0., .2])
        self.object_position = np.array([.3, 0., .02])
        self.gripper = 1.
        self.steps = 0
        self.applied = False
        self.history_resets = 0

    def before_step(self, cumulative_step):
        if cumulative_step != self.steps:
            raise AssertionError('Cumulative step desynchronized')
        if self.condition == 'synthetic_object_shift' and cumulative_step >= 24 and not self.applied:
            self.object_position[0] += .1
            self.applied = True
        if self.condition == 'synthetic_gripper_fault' and cumulative_step == 24:
            self.gripper = -1.
            self.applied = True

    def observe(self):
        if self.condition == 'synthetic_persistent':
            score = 3. if self.steps >= 24 else .05
        elif self.condition == 'synthetic_object_shift':
            score = 3. if self.applied and self.robot[0] < .22 else .05
        elif self.condition == 'synthetic_initial_shift':
            score = 3.
        elif self.condition == 'synthetic_gripper_fault':
            score = 3. if self.gripper < 0 else .05
        else:
            score = .05
        return np.r_[self.robot, score]

    def pose(self):
        return Pose(self.robot, np.array([0., 0., 0., 1.]), self.gripper)

    def step(self, action):
        self.robot = self.robot + np.asarray(action)
        self.steps += 1

    def step_pose(self, pose):
        self.robot = pose.position.copy()
        self.gripper = pose.gripper
        self.steps += 1

    def reset_history(self):
        self.history_resets += 1

    def success(self):
        return bool(self.robot[0] >= .5)

    def terminated(self):
        return False


class SyntheticModels:
    def sample(self, observation, count, rng):
        chunks = rng.normal(0, .001, (count, 16, 3))
        chunks[:, :, 0] += .005
        return chunks

    def detect(self, observation):
        return float(observation[-1])

    def score(self, observation, chunks):
        return np.square(chunks - np.array([.005, 0., 0.])).mean(axis=(1, 2))
