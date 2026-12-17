"""Real physics/camera setup check, without a learned policy or benchmark claim."""

import argparse
import faulthandler
from datetime import datetime, timezone, timedelta
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import traceback

faulthandler.enable()

# Must be selected before importing MuJoCo or OpenGL.
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(__file__).resolve().parents[1]/'.cache'/'numba'))

import numpy as np
from PIL import Image
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from robosuite.utils.transform_utils import quat2axisangle
from OpenGL import GL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output/'simulator_smoke-source.py')
    manifest = dict(
        kind='real_simulator_setup_check', benchmark_results=False,
        description='Absolute-pose hold, real physics and two cameras; no trained policy.',
        recorded_at=datetime.now(timezone(timedelta(hours=3))).isoformat(),
        python=sys.version, platform=platform.platform(), renderer=os.environ['MUJOCO_GL'],
        packages={name: version(name) for name in ('robosuite', 'mujoco', 'numpy', 'scipy', 'numba', 'Pillow')},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=1103, requested_steps=args.steps, maximum_hold_drift_m=.01, tasks=[])
    errors = []
    for task, environment_name in (('can', 'PickPlaceCan'), ('square', 'NutAssemblySquare')):
        env = None
        record = dict(task=task, environment=environment_name, status='started')
        manifest['tasks'].append(record)
        (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        print(f'{task}: constructing simulator ({os.environ["MUJOCO_GL"]})', flush=True)
        try:
            np.random.seed(1103)
            random.seed(1103)
            controller = load_composite_controller_config(controller='BASIC')
            arm_config = controller['body_parts']['right']
            if arm_config['type'] != 'OSC_POSE':
                raise ValueError('Smoke check requires OSC_POSE controller')
            arm_config['input_type'] = 'absolute'
            arm_config['input_ref_frame'] = 'world'
            controller['body_parts'] = {'right': arm_config}
            record['controller'] = controller
            (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
            env = suite.make(
                env_name=environment_name, robots='Panda', controller_configs=controller,
                has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
                camera_names=['agentview', 'robot0_eye_in_hand'], camera_heights=84,
                camera_widths=84, control_freq=20, horizon=args.steps, ignore_done=False,
                hard_reset=False, reward_shaping=False)
            # These task constructors do not forward base MujocoEnv's seed kwarg.
            # Placement samplers use global NumPy; seed both public random sources.
            env.rng = np.random.default_rng(1103)
            np.random.seed(1103)
            random.seed(1103)
            record['seeding'] = 'numpy.random, Python random, env.rng explicitly seeded before reset'
            observation = env.reset()
            print(f'{task}: simulator reset; starting {args.steps} control steps', flush=True)
            initial_pos = observation['robot0_eef_pos'].copy()
            # Legacy eef_quat is the HAND BODY frame, not the grip SITE frame.
            # Absolute OSC controls the site; mixing them can rotate/move the hand.
            target_rot = quat2axisangle(observation['robot0_eef_quat_site'])
            record['orientation_observation_key'] = 'robot0_eef_quat_site'
            record['opengl'] = {}
            for name, key in (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION)):
                value = GL.glGetString(key)
                record['opengl'][name] = value.decode() if value else None
            # Controller absolute input: xyz + axis-angle + gripper.
            action = np.r_[initial_pos, target_rot, 1.]
            if env.action_dim != 7:
                raise ValueError(f'Unexpected controller action dimension {env.action_dim}')
            record['action'] = action.tolist()
            record['action_representation'] = 'world xyz, world axis-angle, gripper; absolute OSC_POSE'
            record['images'] = []
            record['image_shapes'] = {}
            max_drift = 0.
            step_log = []
            for step in range(args.steps):
                observation, reward, done, info = env.step(action)
                if not np.isfinite(env.sim.data.qpos).all() or not np.isfinite(env.sim.data.qvel).all():
                    raise ValueError('Nonfinite simulator state')
                drift = float(np.linalg.norm(observation['robot0_eef_pos'] - initial_pos))
                max_drift = max(max_drift, drift)
                step_log.append(dict(step=step+1, reward=float(reward), eef_drift_m=drift, done=bool(done)))
                if (step+1) % 20 == 0:
                    print(f'{task}: {step+1}/{args.steps} control steps', flush=True)
                if step in (0, args.steps-1):
                    for camera in ('agentview', 'robot0_eye_in_hand'):
                        frame = observation[camera+'_image']
                        if frame.shape != (84, 84, 3) or not np.isfinite(frame).all() or frame.std() < 1:
                            raise ValueError(f'Invalid/blank camera frame: {camera}, {frame.shape}')
                        name = f'{task}-{camera}-step-{step+1:03d}.png'
                        # Raw robosuite image convention is bottom-up; flip for viewing only.
                        Image.fromarray(np.flipud(frame).astype(np.uint8)).save(output/name)
                        record['images'].append(name)
                        record['image_shapes'][camera] = list(frame.shape)
                if done and step+1 < args.steps:
                    raise ValueError('Environment terminated before requested control steps')
            if max_drift > manifest['maximum_hold_drift_m']:
                raise ValueError(f'Absolute-pose hold drift exceeds 1cm: {max_drift:.4f}')
            (output/f'{task}-steps.json').write_text(json.dumps(step_log, indent=2)+'\n')
            record.update(status='passed', completed_steps=len(step_log), max_eef_drift_m=max_drift,
                          task_success=bool(env._check_success()))
        except Exception as error:
            record.update(status='failed', error=str(error), traceback=traceback.format_exc())
            errors.append(task)
        finally:
            if env is not None:
                env.close()
        (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    lines = ['# Real simulator setup check', '',
             '**No trained policy. This is not a manipulation success benchmark.**', '',
             '| Task | Status | Control steps | Max hold drift (m) |', '|---|---|---:|---:|']
    lines.extend(f"| {r['task']} | {r['status']} | {r.get('completed_steps', 0)} | {r.get('max_eef_drift_m', float('nan')):.4f} |"
                 for r in manifest['tasks'])
    lines += ['', 'See manifest.json for exact controller configuration, package versions and errors.',
              'Camera PNGs are flipped vertically for display; policy preprocessing is not validated here.',
              'This modern simulator is not yet validated against the legacy FAIL-Detect data/model stack.']
    for record in manifest['tasks']:
        lines.extend(['', f"## {record['task']}", ''])
        lines.extend(f'![{name}]({name})' for name in record.get('images', []))
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({record['task']: record['status'] for record in manifest['tasks']}))
    raise SystemExit(1 if errors else 0)


if __name__ == '__main__':
    main()
