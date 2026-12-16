"""Short modern-simulator closed-loop pilot using saved best EMA policies."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import faulthandler
import gc
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import time
import traceback

faulthandler.enable()
import h5py
import numpy as np
import torch
from PIL import Image

from sg_recover.policy_pilot import controller_configuration, run_policy_episode, validate_training_artifacts, summarize_pilot_episodes
from sg_recover.training_records import file_sha256, write_csv, write_json


def load_policy(source, task, checkpoint):
    from omegaconf import OmegaConf
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
    specification = OmegaConf.to_container(OmegaConf.load(source/f'diffusion_policy/configs_robomimic/image_{task}_ph_visual_flow_policy_cnn.yaml'), resolve=True)['policy']
    specification.pop('_target_')
    scheduler = specification.pop('noise_scheduler'); scheduler.pop('_target_')
    policy = DiffusionUnetHybridImagePolicy(noise_scheduler=DDPMScheduler(**scheduler), **specification)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('kind') != 'ema_policy_weights' or state['identity']['task'] != task:
        raise ValueError('Wrong checkpoint kind or task')
    policy.load_state_dict(state['ema'])
    # Custom upstream normalizer loading creates new CPU parameters: move AFTER loading.
    policy.to('cuda:0').eval().requires_grad_(False)
    misplaced = [key for key,value in list(policy.named_parameters())+list(policy.named_buffers())
                 if value.device != torch.device('cuda:0')]
    if misplaced: raise RuntimeError('Model tensors are not on CUDA: '+str(misplaced[:8]))
    policy.task = task
    identity = state['identity']; del state; gc.collect()
    return policy, identity


def make_environment(metadata, max_steps):
    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config
    controller = controller_configuration(metadata, load_composite_controller_config(controller='BASIC'))
    original = metadata['env_kwargs']
    kwargs = {key: original[key] for key in ('robots', 'use_object_obs', 'control_freq', 'reward_shaping') if key in original}
    kwargs.update(controller_configs=controller, has_renderer=False, has_offscreen_renderer=True,
                  use_camera_obs=True, camera_names=['agentview', 'robot0_eye_in_hand'],
                  camera_heights=84, camera_widths=84, horizon=max_steps, ignore_done=False, hard_reset=False)
    return suite.make(env_name=metadata['env_name'], **kwargs), kwargs


def frame_panel(observation):
    return np.concatenate([np.flipud(observation[key]) for key in ('agentview_image', 'robot0_eye_in_hand_image')], axis=1)


def write_reports(output, episodes, planned):
    import matplotlib.pyplot as plt
    rows = [{key: row.get(key) for key in ('task', 'seed', 'status', 'success', 'control_steps', 'plans',
             'termination', 'reward_sum', 'inference_seconds', 'wall_seconds', 'peak_gpu_allocated_gib', 'error')}
            for row in episodes]
    write_csv(output/'episodes.csv', rows)
    task_rows = summarize_pilot_episodes(episodes, planned)
    write_csv(output/'task-summary.csv', task_rows)
    if task_rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for axis, field, title in zip(axes, ('success_rate', 'mean_control_steps', 'mean_wall_seconds'),
                                     ('Observed pilot success', 'Mean control steps', 'Mean wall time (s)')):
            axis.bar([r['task'] for r in task_rows], [r[field] for r in task_rows])
            axis.set_title(title)
        rates = np.array([r['success_rate'] for r in task_rows])
        axes[0].errorbar(np.arange(len(task_rows)), rates,
            yerr=np.array([rates-np.array([r['wilson_95_low'] for r in task_rows]),
                           np.array([r['wilson_95_high'] for r in task_rows])-rates]),
            fmt='none', color='black', capsize=5)
        axes[0].set_ylim(0, 1)
        fig.suptitle('Tiny modern-simulator pilot; not the main recovery benchmark')
        fig.tight_layout(); fig.savefig(output/'pilot-dashboard.png', dpi=160); fig.savefig(output/'pilot-dashboard.svg'); plt.close(fig)
    lines = ['# Closed-loop policy pilot', '',
        'Modern robosuite execution only. No score-guided recovery, calibration or main benchmark is run.', '',
        '| Task | Successful / completed | Planned | Wilson 95% interval |', '|---|---:|---:|---|']
    for row in task_rows:
        lines.append(f"| {row['task']} | {row['successes']} / {row['completed_episodes']} | {row['planned_episodes']} | {row['wilson_95_low']:.3f}–{row['wilson_95_high']:.3f} |")
    lines += ['', 'Errors are recorded separately and are not silently counted as completed episodes. A partial run cannot support the planned success estimate.',
        'Only three seeds per task are used by default. The intervals are broad and scene equivalence to the legacy source is unverified.',
        'Training data images, live frames and per-step records are retained for interface diagnosis. Policy weights are frozen.', '',
        'See summary.json, runtime.json, verified-artifacts.json, controller/renderer records, per-step JSONL, plans.json and episode videos.', '']
    if task_rows: lines.append('![Pilot dashboard](pilot-dashboard.png)')
    for path in sorted(output.glob('*/*-final.png')):
        lines.append(f'![{path.parent.name}]({path.relative_to(output).as_posix()})')
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'dataset', 'artifacts', 'source-root', 'output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    os.environ['NUMBA_CACHE_DIR'] = str(output/'.cache/numba')
    config = json.loads(Path(args.config).read_text())
    if not torch.cuda.is_available(): raise RuntimeError('GPU is required for this full-policy pilot')
    if (not config['seeds'] or len(set(config['seeds'])) != len(config['seeds'])
            or any(not isinstance(s, int) for s in config['seeds']) or not 1 <= config['max_steps'] <= 400):
        raise ValueError('Use distinct integer pilot seeds and a 1–400 step budget')
    sys.path.insert(0, args.source_root)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    runtime = {key: version(key) for key in ('torch', 'torchvision', 'numpy', 'scipy', 'h5py',
        'robomimic', 'diffusers', 'robosuite', 'mujoco', 'numba', 'imageio', 'imageio-ffmpeg')}
    write_json(output/'runtime.json', dict(packages=runtime, gpu=torch.cuda.get_device_name(0),
        source_manifest_sha256=file_sha256(Path(args.source_root)/'source-manifest.json'),
        runner_sha256=file_sha256(__file__), legacy_scene_equivalence_verified=False))
    write_json(output/'config.json', config)
    episodes = []; summary = dict(kind='closed_loop_policy_pilot', status='running', episodes=episodes,
        recovery_enabled=False, main_benchmark=False, planned_episodes=2*len(config['seeds']))
    write_json(output/'summary.json', summary)
    started = time.perf_counter()
    try:
        artifacts = validate_training_artifacts(args.artifacts)
        dataset_manifest = json.loads((Path(args.dataset)/'manifest.json').read_text())
        verified = {}
        for task, artifact in artifacts.items():
            checkpoint = Path(artifact['path']); record = artifact['record']
            if file_sha256(checkpoint) != record['sha256']: raise ValueError(f'{task}: checkpoint hash mismatch')
            data = Path(args.dataset)/task/'ph/image_abs.hdf5'
            if file_sha256(data) != record['identity']['source_data_sha256']:
                raise ValueError(f'{task}: Dataset does not match model training identity')
            if file_sha256(Path(args.dataset)/'splits'/f'{task}.json') != record['identity']['split_sha256']:
                raise ValueError(f'{task}: split identity mismatch')
            if record['identity']['source_manifest_sha256'] != file_sha256(Path(args.source_root)/'source-manifest.json'):
                raise ValueError('Upstream source manifest differs from training')
            verified[task] = dict(checkpoint_sha256=record['sha256'], checkpoint_bytes=record['bytes'],
                training_step=record['step'], source_data_sha256=record['identity']['source_data_sha256'])
        write_json(output/'verified-artifacts.json', verified)
        for task in ('can', 'square'):
            print(task, 'loading best EMA policy', flush=True)
            policy, identity = load_policy(Path(args.source_root), task, artifacts[task]['path'])
            if identity != artifacts[task]['record']['identity']: raise ValueError('Weight identity differs from checkpoint metadata')
            with h5py.File(Path(args.dataset)/task/'ph/image_abs.hdf5', 'r') as file:
                metadata = json.loads(file['data'].attrs['env_args'])
                expected = {'can':'PickPlaceCan', 'square':'NutAssemblySquare'}[task]
                if metadata['env_name'] != expected: raise ValueError('Source environment/task mismatch')
                demo = json.loads((Path(args.dataset)/'splits'/f'{task}.json').read_text())['fit'][0]
                reference = np.concatenate([np.flipud(file['data'][demo]['obs'][key][0]) for key in
                    ('agentview_image', 'robot0_eye_in_hand_image')], axis=1)
            Image.fromarray(reference).save(output/f'{task}-training-camera-reference.png')
            for episode_index, seed in enumerate(config['seeds']):
                directory = output/f'{task}-{seed}'; directory.mkdir()
                row = dict(task=task, seed=seed, status='started', success=False)
                episodes.append(row); write_json(output/'summary.json', summary)
                environment = None; writer = None; episode_start = time.perf_counter()
                try:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    environment, environment_config = make_environment(metadata, config['max_steps'])
                    environment.rng = np.random.default_rng(seed)
                    random.seed(seed); np.random.seed(seed)
                    policy.reset(); policy.global_eps = None
                    if environment.action_dim != 7: raise ValueError('Expected 7D absolute controller')
                    write_json(directory/'environment.json', dict(source_metadata=metadata, modern_configuration=environment_config,
                        legacy_scene_equivalence_verified=False, policy_quaternion='robot0_eef_quat (legacy body)',
                        controller_pose='grip site; absolute world xyz/axis-angle', image_vertical_flip_for_inference=False))
                    if episode_index == 0:
                        import imageio.v2 as imageio
                        writer = imageio.get_writer(str(directory/'rollout.mp4'), fps=20, codec='libx264', macro_block_size=1)
                    def frame(observation, step):
                        panel = frame_panel(observation)
                        if writer is not None: writer.append_data(panel)
                        if step == 0: Image.fromarray(panel).save(directory/f'{task}-initial.png')
                    def predict(observations):
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=config['mixed_precision']):
                            values = {key: torch.from_numpy(value).to('cuda:0') for key,value in observations.items()}
                            prediction = policy.predict_action(values)['action_pred']
                        torch.cuda.synchronize()
                        return prediction.float().cpu().numpy()[0]
                    with (directory/'steps.jsonl').open('w') as log, (directory/'plans.jsonl').open('w') as plan_log:
                        def plan(record):
                            plan_log.write(json.dumps(record)+'\n'); plan_log.flush()
                        def step(record):
                            if not np.isfinite(environment.sim.data.qpos).all() or not np.isfinite(environment.sim.data.qvel).all():
                                raise ValueError('Nonfinite simulator state')
                            log.write(json.dumps(record)+'\n'); log.flush()
                            if record['step'] % 40 == 0:
                                print(task, seed, 'step', record['step'], 'success', record['success'], flush=True)
                        torch.cuda.reset_peak_memory_stats()
                        result, steps, plans, initial, final = run_policy_episode(environment, predict,
                            max_steps=config['max_steps'], on_frame=frame, on_step=step, on_plan=plan)
                    from OpenGL import GL
                    gl = {name: (GL.glGetString(key) or b'').decode() for name,key in
                          (('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION))}
                    write_json(directory/'renderer.json', gl)
                    Image.fromarray(frame_panel(final)).save(directory/f'{task}-final.png')
                    write_json(directory/'plans.json', plans)
                    scalar_steps = [{key: record[key] for key in ('step', 'plan', 'plan_action_index', 'reward', 'success', 'done', 'env_step_seconds', 'target_position_error_m')} for record in steps]
                    write_csv(directory/'steps.csv', scalar_steps)
                    row.update(result, status='completed', peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
                except Exception as error:
                    row.update(status='error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
                    raise
                finally:
                    if writer is not None: writer.close()
                    if environment is not None: environment.close()
                    row['wall_seconds'] = time.perf_counter()-episode_start
                    write_json(directory/'episode.json', row)
                    write_json(output/'summary.json', summary)
                    write_reports(output, episodes, len(config['seeds']))
                print(task, seed, row['termination'], 'success', row['success'], flush=True)
            del policy; gc.collect(); torch.cuda.empty_cache()
        summary['status'] = 'completed_pilot'
    except Exception as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        summary['elapsed_seconds'] = time.perf_counter()-started
        write_json(output/'summary.json', summary)
        write_reports(output, episodes, len(config['seeds']))
        print('FINAL STATUS:', summary['status'], flush=True)


if __name__ == '__main__':
    main()
