"""Can episodes that render only used camera frames, with grasp progress, and demo replay state mapping.

Rendering takes most of the simulator time on Kaggle (Mesa on the CPU). The
policy sees two frames per eight-step chunk, so the other six are skipped.
Physics, controller, action conversion and observation format are the ones
in ``policy_pilot``.
"""
import time
import xml.etree.ElementTree as ElementTree

import numpy as np

from sg_recover.policy_pilot import ObservationHistory
from sg_recover.training_data import RGB_KEYS, executed_chunk

LIFT_HEIGHT = .04  # metres above the can's initial height


class CanScene:
    """Thin wrapper over robosuite PickPlaceCan with on-demand cameras."""
    def __init__(self, environment):
        self.environment = environment

    def cameras(self, enabled):
        for key in RGB_KEYS:
            self.environment.modify_observable(key, 'enabled', enabled)

    def observe(self, images=True):
        self.cameras(images)
        observation = self.environment._get_observations(force_update=True)
        self.cameras(False)
        return observation

    def reset(self):
        self.cameras(True)
        self.environment.reset()
        return self.observe()

    def step(self, action):
        self.cameras(False)
        _, reward, done, _ = self.environment.step(action)
        return float(reward), bool(done)

    def can_position(self):
        return np.array(self.environment.sim.data.body_xpos[self.environment.obj_body_id['Can']])

    def grasped(self):
        environment = self.environment
        return bool(environment._check_grasp(gripper=environment.robots[0].gripper,
                                             object_geoms=environment.objects[environment.object_id]))

    def success(self):
        return bool(self.environment._check_success())


def run_can_episode(scene, predict, *, max_steps=400, chunk=8, on_frame=None):
    """One closed-loop episode. ``predict`` returns the full unnormalized (16, 10) chunk.

    ``on_frame(observation, step)`` receives every rendered observation:
    step 0, then the last two of each chunk.
    """
    if max_steps < 1:
        raise ValueError('Control-step budget must be positive')
    started = time.perf_counter(); inference = 0.
    history = ObservationHistory()
    observation = scene.reset(); history.append(observation)
    if on_frame: on_frame(observation, 0)
    start_height = scene.can_position()[2]
    record = dict(success=False, grasped=False, lifted=False, first_grasp_step=None, first_lift_step=None,
                  minimum_reach_m=float('inf'), maximum_can_rise_m=0., chunks=0)
    rows, step, done = [], 0, False
    while step < max_steps and not (record['success'] or done):
        tick = time.perf_counter()
        prediction = np.asarray(predict(history.batch())); inference += time.perf_counter()-tick
        if prediction.shape != (16, 10):
            raise ValueError('Expected a full unnormalized (16,10) action prediction')
        record['chunks'] += 1
        for offset, action in enumerate(executed_chunk(prediction)[:chunk]):
            if step == max_steps: break
            _, done = scene.step(action); step += 1
            used = offset >= chunk-2
            observation = scene.observe(images=used)
            if used:
                history.append(observation)
                if on_frame: on_frame(observation, step)
            can, hand = scene.can_position(), np.asarray(observation['robot0_eef_pos'])
            rise = float(can[2]-start_height); grasped = scene.grasped()
            record['success'] = scene.success()
            record['minimum_reach_m'] = min(record['minimum_reach_m'], float(np.linalg.norm(can-hand)))
            record['maximum_can_rise_m'] = max(record['maximum_can_rise_m'], rise)
            if grasped and not record['grasped']: record.update(grasped=True, first_grasp_step=step)
            if grasped and rise > LIFT_HEIGHT and not record['lifted']: record.update(lifted=True, first_lift_step=step)
            row = dict(step=step, chunk=record['chunks']-1, gripper=float(action[6]), grasped=grasped,
                       target_error_m=float(np.linalg.norm(action[:3]-hand)),
                       **{f'eef_{n}': float(v) for n, v in zip('xyz', hand)},
                       **{f'can_{n}': float(v) for n, v in zip('xyz', can)})
            if not all(np.isfinite(v) for v in row.values()): raise ValueError('Nonfinite simulator state')
            rows.append(row)
            if record['success'] or done: break
    record.update(control_steps=step, termination='success' if record['success'] else 'environment_done' if done else 'step_budget',
                  inference_seconds=inference, wall_seconds=time.perf_counter()-started)
    return record, rows


def joint_layout(xml):
    """Joint name -> qpos slice for a compiled MJCF, in MuJoCo's body-first order."""
    widths = dict(free=7, ball=4, slide=1, hinge=1)
    layout, address = {}, 0
    def visit(body):
        nonlocal address
        for element in body:
            if element.tag not in ('joint', 'freejoint'): continue
            kind = 'free' if element.tag == 'freejoint' else element.get('type', 'hinge')
            layout[element.get('name', f'unnamed_{address}')] = slice(address, address+widths[kind])
            address += widths[kind]
        for element in body:
            if element.tag == 'body': visit(element)
    for world in ElementTree.fromstring(xml).iter('worldbody'):
        visit(world)
    velocities = sum(dict(((7, 6), (4, 3), (1, 1)))[s.stop-s.start] for s in layout.values())
    return layout, address, velocities


def recorded_joint_positions(xml, state):
    """Named joint positions from a flattened [time, qpos, qvel] recorded state."""
    layout, positions, velocities = joint_layout(xml)
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (1+positions+velocities,):
        raise ValueError(f'Recorded state has {state.shape} values; its model implies {1+positions+velocities}')
    return {name: state[1:1+positions][where] for name, where in layout.items()}


def modern_joint_name(name):
    """robosuite 1.5 names the single arm's gripper ``gripper0_right_*``."""
    if name.startswith('gripper0_') and not name.startswith('gripper0_right_'):
        return 'gripper0_right_'+name[len('gripper0_'):]
    return name


def apply_recorded_start(scene, xml, state):
    """Set robot, gripper and can joints by NAME; never copies a raw state vector."""
    simulator = scene.environment.sim
    recorded = {modern_joint_name(k): v for k, v in recorded_joint_positions(xml, state).items()}
    needed = [f'robot0_joint{i}' for i in range(1, 8)]+['gripper0_right_finger_joint1', 'gripper0_right_finger_joint2', 'Can_joint0']
    missing = [name for name in needed if name not in recorded]
    if missing: raise ValueError(f'Recorded model lacks joints: {missing}')
    for name in needed:
        value = recorded[name]
        simulator.data.set_joint_qpos(name, value if len(value) > 1 else value[0])
        simulator.data.set_joint_qvel(name, np.zeros(6) if len(value) > 1 else 0.)
    simulator.forward()
    return needed


def replay_actions(scene, actions, recorded_eef=None):
    """Open-loop absolute actions; reports success, lifting and end-effector agreement."""
    start = scene.can_position()[2]; success = lifted = False; errors = []
    for index, action in enumerate(np.asarray(actions)):
        _, done = scene.step(action)
        observation = scene.observe(images=False)
        if recorded_eef is not None and index+1 < len(recorded_eef):
            errors.append(float(np.linalg.norm(np.asarray(observation['robot0_eef_pos'])-recorded_eef[index+1])))
        lifted |= scene.grasped() and scene.can_position()[2]-start > LIFT_HEIGHT
        success |= scene.success()
        if success or done: break
    return dict(success=bool(success), lifted=bool(lifted), steps=index+1,
                median_eef_error_m=float(np.median(errors)) if errors else None,
                maximum_eef_error_m=float(np.max(errors)) if errors else None)
