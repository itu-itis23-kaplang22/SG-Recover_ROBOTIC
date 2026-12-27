"""Deterministic Can disturbance components, scheduled by physical control time."""
from dataclasses import dataclass,asdict
import numpy as np

CONDITIONS=('nominal','object_displacement','initial_pose_shift','gripper_open','camera_shift')


@dataclass(frozen=True)
class ProbeDisturbances:
    """Provisional component-test values; not a locked benchmark protocol."""
    onset:int=48
    gripper_duration:int=4
    object_onset:int|None=None  # None preserves the original component-probe clock.
    object_translation:tuple=(0.,.04,0.)
    initial_translation:tuple=(.04,0.,0.)
    camera_up:float=.10
    object_xy_low:tuple=(-.4,-.7)
    object_xy_high:tuple=(.5,.4)

    def __post_init__(self):
        if not isinstance(self.onset,int) or self.onset<0 or not isinstance(self.gripper_duration,int) or self.gripper_duration<1:
            raise ValueError('Nonnegative onset and positive gripper duration required')
        if self.object_onset is not None and (not isinstance(self.object_onset,int) or self.object_onset<0):
            raise ValueError("Object onset must be a nonnegative physical step")
        for vector in (self.object_translation,self.initial_translation):
            if np.shape(vector)!=(3,) or not np.isfinite(vector).all():raise ValueError('Finite 3D translations required')
        if not np.isfinite(self.camera_up) or self.camera_up<=0:raise ValueError('Positive camera shift required')
        low,high=np.asarray(self.object_xy_low),np.asarray(self.object_xy_high)
        if low.shape!=(2,) or high.shape!=(2,) or not np.isfinite([low,high]).all() or not np.all(low<high):
            raise ValueError('Explicit finite object-position envelope required')


class DisturbedCanScene:
    """Wrap CanScene so every step, including rewind, shares one event clock.

    Only reset starts a new episode. Observation refresh/history resets never
    reset the disturbance clock or restore moved objects/cameras. This wrapper
    never samples policy randomness and supports only named Can/world camera.
    """
    def __init__(self,scene,condition,config=None):
        if condition not in CONDITIONS:raise ValueError('Unknown disturbance condition')
        self.scene,self.condition,self.config=scene,condition,config or ProbeDisturbances()
        self.camera_baseline=None;self.initialized=False

    def __getattr__(self,name):return getattr(self.scene,name)

    def _move_can(self,translation,kind):
        sim=self.scene.environment.sim
        before=np.asarray(sim.data.get_joint_qpos('Can_joint0'),dtype=float).copy()
        if before.shape!=(7,) or not np.isfinite(before).all():raise ValueError('Expected Can free-joint pose')
        after=before.copy();after[:3]+=translation
        if np.any(after[:2]<self.config.object_xy_low) or np.any(after[:2]>self.config.object_xy_high):
            raise ValueError('Can translation exceeds provisional object-position envelope')
        sim.data.set_joint_qpos('Can_joint0',after);sim.forward()
        self.events.append(dict(kind=kind,cumulative_step=self.steps,before=before.tolist(),after=after.tolist(),
            orientation_and_velocity_preserved=True))

    def reset(self):
        self.scene.reset();self.steps=0;self.events=[];self.fired=False
        self.last_requested=self.last_applied=None
        if self.condition=='initial_pose_shift':
            self._move_can(np.asarray(self.config.initial_translation),'initial_pose_shift')
        if self.condition=='camera_shift':
            sim=self.scene.environment.sim;camera=sim.model.camera_name2id('agentview')
            if int(sim.model.cam_bodyid[camera])!=0:raise ValueError('Expected world-mounted agentview camera')
            if self.camera_baseline is None:self.camera_baseline=np.asarray(sim.model.cam_pos[camera]).copy()
            sim.model.cam_pos[camera]=self.camera_baseline+np.array([0.,0.,self.config.camera_up]);sim.forward()
            self.events.append(dict(kind='persistent_camera_shift',cumulative_step=0,
                before=self.camera_baseline.tolist(),after=np.asarray(sim.model.cam_pos[camera]).tolist()))
        self.initialized=True
        return self.scene.observe()

    def step(self,action):
        if not self.initialized:raise RuntimeError('Reset the scene once before stepping')
        requested=np.asarray(action,dtype=float)
        if requested.shape!=(7,) or not np.isfinite(requested).all():raise ValueError('Finite physical 7D command required')
        if self.condition=='object_displacement' and not self.fired and self.steps==(self.config.onset if self.config.object_onset is None else self.config.object_onset):
            self._move_can(np.asarray(self.config.object_translation),'one_time_object_displacement');self.fired=True
        applied=requested.copy()
        if self.condition=='gripper_open':
            if self.steps==self.config.onset:self.events.append(dict(kind='gripper_fault_begin',cumulative_step=self.steps))
            if self.config.onset<=self.steps<self.config.onset+self.config.gripper_duration:applied[6]=-1.
            if self.steps==self.config.onset+self.config.gripper_duration:self.events.append(dict(kind='gripper_fault_end',cumulative_step=self.steps))
        result=self.scene.step(applied)
        self.last_requested,self.last_applied=requested.copy(),applied.copy();self.steps+=1
        return result

    def specification(self):
        return dict(condition=self.condition,config=asdict(self.config),clock='cumulative physical control steps; zero based onset',
            status='component_probe_only_not_locked_main_protocol',initial_shift_outside_training_distribution_verified=False,
            envelope_note='Coordinate envelope only; collision-free placement is not certified')
