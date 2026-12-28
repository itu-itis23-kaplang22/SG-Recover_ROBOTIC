"""Rewind that opens a closed but empty gripper (follow-up experiment, decision 0010).

The original rewind keeps the last gripper command. After a missed grasp or a
drop, the arm therefore returns with a closed, empty gripper, which no
demonstration contains. Here the fingers decide: during a rewind, a gripper that
is commanded closed but is narrower than ``EMPTY_WIDTH`` holds nothing and is
opened for the rest of that rewind. Only the robot's own finger sensor is used.
"""
import numpy as np

from .live_recovery import LiveRecoveryEnvironment
from .rewind import Pose

# Recorded runs (SG-19, SG-20): at least 0.039 m around the can, below 0.003 m when closed and empty.
EMPTY_WIDTH = .03


class ReleasingRecoveryEnvironment(LiveRecoveryEnvironment):
    def reset(self, seed, condition):
        super().reset(seed, condition); self.releasing = False; self.releases = 0

    def finger_width(self):
        left, right = np.asarray(self.last['robot0_gripper_qpos'], dtype=float)
        return abs(left-right)

    def step(self, action):
        self.releasing = False
        super().step(action)

    def step_pose(self, pose):
        if not self.releasing and pose.gripper > 0 and self.finger_width() < EMPTY_WIDTH:
            self.releasing = True; self.releases += 1
        super().step_pose(Pose(pose.position, pose.quaternion, -1.) if self.releasing else pose)
