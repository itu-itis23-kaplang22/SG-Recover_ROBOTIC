"""Robot-only simulator adapter for the recovery engine; no Torch dependency."""
import numpy as np
from scipy.spatial.transform import Rotation

from sg_recover.policy_pilot import ObservationHistory
from sg_recover.rewind import Pose
from sg_recover.training_data import decode_actions


class LiveRecoveryEnvironment:
    """Factory returns an already initialized CanScene; no reset occurs mid-run.

    ``unnormalize`` maps normalized model 10D actions into physical 10D
    actions exactly once. ``transform`` may convert history arrays to Torch
    tensors for FrozenScoreModels. A disturbance callback is invoked once per
    cumulative step, including rewind steps. No object/simulator rewind API
    exists in this adapter.
    """
    def __init__(self, factory, unnormalize, *, bounds, budget=400, transform=lambda x:x,
                 disturbance=None, on_step=None, initial_gripper=-1.):
        self.factory,self.unnormalize,self.transform=factory,unnormalize,transform
        self.bounds=np.asarray(bounds,dtype=float)
        if self.bounds.shape!=(2,3) or not np.isfinite(self.bounds).all() or not np.all(self.bounds[0]<self.bounds[1]):
            raise ValueError('Provide explicit finite lower/upper workspace bounds')
        if not isinstance(budget,int) or budget<1:raise ValueError('Positive cumulative budget required')
        self.budget,self.disturbance,self.on_step=budget,disturbance,on_step
        self.initial_gripper=float(initial_gripper);self.scene=None

    def reset(self,seed,condition):
        self.close()
        self.scene=self.factory(seed,condition)
        self.steps=0;self.done=False;self.pending=None;self.last_gripper=self.initial_gripper
        self.history=ObservationHistory();self.last=self.scene.observe();self.history.append(self.last)

    def observe(self):return self.transform(self.history.batch())

    def pose(self):
        if 'robot0_eef_quat_site' not in self.last:
            raise ValueError('Grip-site quaternion is required for controller pose; body-frame fallback is forbidden')
        return Pose(self.last['robot0_eef_pos'],self.last['robot0_eef_quat_site'],self.last_gripper)

    def before_step(self,cumulative_step):
        if cumulative_step!=self.steps or self.pending is not None:raise ValueError('Each cumulative step must be scheduled exactly once')
        if self.disturbance is not None:self.disturbance(self.scene,cumulative_step)
        self.pending=cumulative_step

    def step(self,action):
        value=np.asarray(action,dtype=float)
        if value.shape!=(10,) or not np.isfinite(value).all():raise ValueError('Expected a finite normalized 10D action')
        physical=np.asarray(self.unnormalize(value),dtype=float)
        if physical.shape!=(10,):raise ValueError('Normalizer must return one physical 10D action')
        self._advance(decode_actions(physical),'policy')

    def step_pose(self,pose):
        self._advance(np.r_[pose.position,Rotation.from_quat(pose.quaternion).as_rotvec(),pose.gripper],'rewind')

    def _advance(self,action,kind):
        if self.pending!=self.steps:raise ValueError('Call before_step before every physical control step')
        if self.steps>=self.budget or self.done:raise RuntimeError('Cumulative budget or environment is exhausted')
        action=np.asarray(action,dtype=float)
        if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Expected finite physical 7D command')
        if np.any(action[:3]<self.bounds[0]) or np.any(action[:3]>self.bounds[1]):raise ValueError('Command outside the explicit workspace')
        _,done=self.scene.step(action)
        self.steps+=1;self.pending=None;self.done=bool(done);self.last_gripper=float(action[6])
        self.last=self.scene.observe();self.history.append(self.last)
        if self.on_step:
            self.on_step(dict(step=self.steps,kind=kind,action=action.tolist(),
                eef_position=np.asarray(self.last['robot0_eef_pos']).tolist(),
                can_position=self.scene.can_position().tolist(),grasped=self.scene.grasped(),success=self.scene.success()))

    def reset_history(self):
        self.last=self.scene.observe();self.history=ObservationHistory();self.history.append(self.last)

    def success(self):return self.scene.success()
    def terminated(self):return self.done
    def close(self):
        if self.scene is not None:
            self.scene.environment.close();self.scene=None
