"""Testable live-policy input/output contract and short diagnostic episode loop."""
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
from sg_recover.training_data import RGB_KEYS, LOWDIM_SHAPES, executed_chunk


class ObservationHistory:
    def __init__(self, raw_image_convention='opengl'):
        if raw_image_convention not in ('opengl', 'opencv'):
            raise ValueError('Declare the raw renderer image convention')
        self.raw_image_convention = raw_image_convention
        self.frames = deque(maxlen=2)

    def append(self, observation):
        result = {}
        for key in RGB_KEYS:
            value = np.asarray(observation[key])
            if value.dtype != np.uint8 or value.shape != (84, 84, 3):
                raise ValueError(f'Unexpected camera representation: {key}')
            # Robomimic EnvRobosuite.get_observation flips raw OpenGL rows
            # even when postprocess_visual_obs=False while saving datasets.
            if self.raw_image_convention == 'opengl':
                value = value[::-1].copy()
            result[key] = np.moveaxis(value, -1, 0).astype(np.float32)/255.
        for key, shape in LOWDIM_SHAPES.items():
            value = np.asarray(observation[key], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid robot observation: {key}')
            result[key] = value.copy()
        self.frames.append(result)
        if len(self.frames) == 1:
            self.frames.append({key: value.copy() for key, value in result.items()})

    def batch(self):
        if len(self.frames) != 2:
            raise ValueError('History must be initialized before inference')
        return {key: np.stack([frame[key] for frame in self.frames])[None]
                for key in self.frames[0]}


def validate_training_artifacts(root, tasks=('can', 'square'), *, allow_paused=False):
    """Validate file presence/sizes and metadata; caller verifies complete hashes."""
    root = Path(root)
    summary = json.loads((root/'summary.json').read_text())
    statuses = {'completed_stage', 'paused'} if allow_paused else {'completed_stage'}
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= {'can', 'square'}:
        raise ValueError('Select unique tasks from can and square')
    if summary.get('status') not in statuses:
        raise ValueError('Select the completed training output version')
    result = {}
    for task in tasks:
        record = json.loads((root/task/'checkpoints.json').read_text())['best']
        if record.get('kind') != 'ema_policy_weights' or record['file'] != 'best.pt':
            raise ValueError('Expected the recorded best EMA evaluation checkpoint')
        path = root/task/'best.pt'
        if not path.is_file() or path.stat().st_size != record['bytes']:
            raise ValueError(f'{task}: actual best.pt is missing or has an unexpected size; attach saved training output, not the report ZIP')
        result[task] = {'path': str(path), 'record': record}
    return result


def controller_configuration(source_metadata, composite):
    """Map legacy controller gains to explicit modern absolute/world OSC_POSE."""
    import copy
    config = copy.deepcopy(composite)
    arm = config['body_parts']['right']
    legacy = source_metadata.get('env_kwargs', {}).get('controller_configs', {})
    if legacy.get('type') != 'OSC_POSE' or arm.get('type') != 'OSC_POSE':
        raise ValueError('Pilot requires the expected OSC_POSE controller')
    for key in ('kp', 'damping_ratio', 'impedance_mode', 'kp_limits', 'damping_ratio_limits',
                'position_limits', 'orientation_limits', 'uncouple_pos_ori', 'interpolation', 'ramp_ratio'):
        if key in legacy:
            arm[key] = legacy[key]
    if 'damping' in legacy and 'damping_ratio' not in legacy:
        arm['damping_ratio'] = legacy['damping']
    if 'damping_limits' in legacy and 'damping_ratio_limits' not in legacy:
        arm['damping_ratio_limits'] = legacy['damping_limits']
    arm.update(input_type='absolute', input_ref_frame='world')
    config['body_parts'] = {'right': arm}
    return config


def run_policy_episode(environment, predict, *, max_steps=400, on_frame=None, on_step=None, on_plan=None,
                       raw_image_convention='opengl'):
    """Eight actions per replan; every physical observation updates history.

    predict returns the complete UNNORMALIZED (16,10) sequence. No recovery,
    clipping, simulator-state rewind or policy weight updates occur here.
    """
    if max_steps < 1:
        raise ValueError('Control-step budget must be positive')
    history = ObservationHistory(raw_image_convention=raw_image_convention)
    initial = environment.reset()
    history.append(initial)
    if on_frame: on_frame(initial, 0)
    rows, plans = [], []
    observation = initial
    success, done = False, False
    while len(rows) < max_steps:
        started = time.perf_counter()
        prediction = np.asarray(predict(history.batch()))
        inference = time.perf_counter()-started
        if prediction.shape != (16, 10):
            raise ValueError('Expected a full unnormalized (16,10) action prediction')
        actions = executed_chunk(prediction)
        plan_id = len(plans)
        plans.append(dict(plan=plan_id, at_control_step=len(rows), inference_seconds=inference,
                          prediction=prediction.tolist(), execution_indices=[1, 9]))
        if on_plan: on_plan(plans[-1])
        for offset, action in enumerate(actions):
            if len(rows) == max_steps: break
            started = time.perf_counter()
            observation, reward, done, _ = environment.step(action)
            seconds = time.perf_counter()-started
            history.append(observation)
            success = bool(environment._check_success())
            row = dict(step=len(rows)+1, plan=plan_id, plan_action_index=offset+1,
                       reward=float(reward), success=success, done=bool(done),
                       env_step_seconds=seconds, action=action.tolist(),
                       eef_pos=np.asarray(observation['robot0_eef_pos']).tolist(),
                       target_position_error_m=float(np.linalg.norm(action[:3]-observation['robot0_eef_pos'])))
            if not np.isfinite(reward) or not np.isfinite(row['target_position_error_m']):
                raise ValueError('Nonfinite reward or end-effector tracking measurement')
            rows.append(row)
            if on_step: on_step(row)
            if on_frame: on_frame(observation, len(rows))
            if success or done: break
        if success or done: break
    return dict(success=success, control_steps=len(rows), plans=len(plans),
                termination='success' if success else 'environment_done' if done else 'step_budget',
                reward_sum=sum(row['reward'] for row in rows),
                inference_seconds=sum(plan['inference_seconds'] for plan in plans)), rows, plans, initial, observation


def summarize_pilot_episodes(episodes, planned_per_task):
    from sg_recover.statistics import wilson
    rows = []
    for task in ('can', 'square'):
        attempted = [row for row in episodes if row['task']==task]
        valid = [row for row in attempted if row['status']=='completed']
        if not valid: continue
        successes = sum(row['success'] for row in valid)
        low, high = wilson([row['success'] for row in valid])
        rows.append(dict(task=task, completed_episodes=len(valid), planned_episodes=planned_per_task,
            attempted_episodes=len(attempted), error_episodes=sum(row['status']=='error' for row in attempted),
            completion_fraction=len(valid)/planned_per_task, successes=successes,
            success_rate=successes/len(valid), wilson_95_low=low, wilson_95_high=high,
            mean_control_steps=float(np.mean([row['control_steps'] for row in valid])),
            mean_wall_seconds=float(np.mean([row['wall_seconds'] for row in valid]))))
    return rows
