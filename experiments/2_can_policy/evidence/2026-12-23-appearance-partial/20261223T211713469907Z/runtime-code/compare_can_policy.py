"""Frozen step-3500 Can policy: reference replay, paired images and matched rollout."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import json
from pathlib import Path
import random
import sys
import traceback
from importlib.metadata import version

import h5py
import numpy as np
import torch

from diagnose_can_replay import make_environment, one_demo, panel, telemetry, plot_tracking
from sg_recover.fast_policy import build_policy, sample_actions
from sg_recover.live_rollout import CanScene, apply_recorded_start, modern_joint_name, recorded_joint_positions
from sg_recover.matched_policy import (stored_history, paired_inputs, action_metrics, matched_rollout,
    comparison_summary, write_comparison_report)
from sg_recover.replay_diagnostics import compare_start, named_velocities
from sg_recover.training_data import RGB_KEYS, LOWDIM_SHAPES
from sg_recover.training_records import file_sha256, write_json, write_csv


def restore_frame(scene, trajectory, index, seed):
    """The same named qpos/qvel transfer as notebook 11; never a raw-state load."""
    random.seed(seed); np.random.seed(seed)
    scene.environment.rng = np.random.default_rng(seed)
    scene.reset()
    xml = trajectory.attrs['model_file']
    xml = xml.decode() if isinstance(xml, bytes) else str(xml)
    state = np.asarray(trajectory['states'][index])
    needed = apply_recorded_start(scene, xml, state)
    velocities = named_velocities(xml, state)
    for name in needed:
        value = velocities[name]
        scene.environment.sim.data.set_joint_qvel(name, value if len(value) > 1 else value[0])
    scene.environment.sim.forward()
    observation = scene.observe()
    recorded = {key: trajectory['obs'][key][index] for key in LOWDIM_SHAPES}
    positions = {modern_joint_name(k): v for k, v in recorded_joint_positions(xml, state).items()}
    check = compare_start(recorded, observation, positions['Can_joint0'],
                          np.asarray(scene.environment.sim.data.get_joint_qpos('Can_joint0')))
    return observation, check


def seed_noise(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def predict(policy, batch, sampler_steps, seed):
    seed_noise(seed)
    tensors = {key: torch.from_numpy(value).to('cuda:0') for key, value in batch.items()}
    # FP32 makes the image intervention independent of autocast choices.
    with torch.inference_mode():
        result = sample_actions(policy, tensors, sampler_steps)
    return result.float().cpu().numpy()[0]


def offline_comparison(file, metadata, demos, policy, output, config, rows):
    from PIL import Image
    for demo_index, demo in enumerate(demos):
        trajectory = file['data'][demo]
        directory = output/'offline'/demo; directory.mkdir(parents=True)
        scene = None
        try:
            env, _ = make_environment(metadata, 400); scene = CanScene(env)
            for index in config['offline_indices']:
                if index >= len(trajectory['actions']): continue
                live_frames, checks = [], []
                for frame_index in (max(0, index-1), index):
                    observation, check = restore_frame(scene, trajectory, frame_index, 12000+demo_index)
                    live_frames.append(observation); checks.append(check)
                write_json(directory/f'frame-{index}-start-checks.json', checks)
                if not all(c['matched'] for c in checks):
                    raise ValueError(f'{demo} frame {index}: named-state observation checks did not match')
                stored = stored_history(trajectory, index)
                batches = paired_inputs(stored, live_frames)
                reference_indices = np.clip(np.arange(index-1, index+15), 0, len(trajectory['actions'])-1)
                reference = trajectory['actions'][:][reference_indices]
                predictions = {}
                payload = dict(reference_actions=reference)
                payload.update({f'{mode}__{key}': value for mode, batch in batches.items() for key, value in batch.items()})
                np.savez_compressed(directory/f'frame-{index}-inputs.npz', **payload)
                for sampler_steps in config['offline_sampler_steps']:
                    for draw in range(config['offline_draws']):
                        noise_seed = 31000+demo_index*1000+index*10+draw
                        for mode, batch in batches.items():
                            prediction = predict(policy, batch, sampler_steps, noise_seed)
                            predictions[f'{mode}_{sampler_steps}_{draw}'] = prediction
                            np.save(directory/f'frame-{index}-{mode}-{sampler_steps}-{draw}-prediction.npy', prediction)
                            rows.extend(dict(demo=demo, frame=index, input=mode, sampler_steps=sampler_steps,
                                draw=draw, noise_seed=noise_seed, **metric) for metric in action_metrics(prediction, reference))
                differences = {key: dict(mean_abs_rgb=float(np.abs(live_frames[-1][key][::-1].astype(float)-trajectory['obs'][key][index]).mean())) for key in RGB_KEYS}
                differences.update({key: dict(l2_difference=float(np.linalg.norm(live_frames[-1][key]-trajectory['obs'][key][index]))) for key in LOWDIM_SHAPES})
                write_json(directory/f'frame-{index}-observation-differences.json', differences)
                # Full inputs and raw unnormalized predictions allow independent metric recomputation.
                payload.update(predictions)
                np.savez_compressed(directory/f'frame-{index}-predictions-and-inputs.npz', **payload)
                stored_panel = panel({key: trajectory['obs'][key][index] for key in RGB_KEYS}, False)
                Image.fromarray(np.concatenate((stored_panel, panel(live_frames[-1], True)), axis=0)).save(directory/f'frame-{index}-stored-vs-live.png')
                write_csv(output/'offline-action-errors.csv', rows)
                print('OFFLINE', demo, 'frame', index, 'complete', flush=True)
        except Exception as error:
            write_json(directory/'error.json', dict(error=str(error), traceback=traceback.format_exc()))
            raise
        finally:
            if scene is not None: scene.environment.close()


def policy_episode(file, metadata, demo, seed, policy, output, sampler_steps):
    import imageio.v2 as imageio
    from PIL import Image
    directory = output/'policy'/demo; directory.mkdir(parents=True)
    record = dict(demo=demo, status='started', success=False, sampler_steps=sampler_steps, precision='float32')
    scene = writer = None; scalar_rows = []
    try:
        trajectory = file['data'][demo]
        env, configuration = make_environment(metadata, 400); scene = CanScene(env)
        initial, check = restore_frame(scene, trajectory, 0, seed)
        record['start'] = check
        write_json(directory/'episode.json', record)
        if not check['matched']: raise ValueError('Policy start mismatch; no actions executed')
        write_json(directory/'environment.json', dict(configuration=configuration,
            qpos_qvel_transfer='Same named robot/gripper/Can mapping as notebook 11',
            full_legacy_scene_equivalence=False, controller_hidden_state_reconstructed=False,
            raw_images='opengl', inference_flip_count=1, observation_history='latest two at every control step'))
        writer = imageio.get_writer(str(directory/'rollout.mp4'), fps=20, codec='libx264', macro_block_size=1)
        Image.fromarray(panel(initial, True)).save(directory/'initial.png')
        call_index = 0
        def prediction(batch):
            nonlocal call_index
            value = predict(policy, batch, sampler_steps, 51000+(seed-12000)*1000+call_index)
            call_index += 1
            return value
        with (directory/'steps.jsonl').open('w') as stream, (directory/'plans.jsonl').open('w') as plans:
            def step(row, observation):
                index = row['step']
                reference = trajectory['obs']['robot0_eef_pos'][index] if index < len(trajectory['obs']['robot0_eef_pos']) else None
                scalar = telemetry(scene, observation, index, np.asarray(row['action']), reference)
                scalar.update(plan=row['plan'], plan_action_index=row['plan_action_index'], can_rise_m=row['can_rise_m'])
                scalar_rows.append(scalar)
                stream.write(json.dumps(scalar, allow_nan=False)+'\n'); stream.flush()
                if index % 40 == 0: print('POLICY', demo, index, 'success', scalar['success'], flush=True)
            def plan(row):
                plans.write(json.dumps(row, allow_nan=False)+'\n'); plans.flush()
            result = matched_rollout(scene, initial, prediction, max_steps=400,
                on_frame=lambda observation, _: writer.append_data(panel(observation, True)), on_step=step, on_plan=plan)
        Image.fromarray(panel(scene.observe(), True)).save(directory/'final.png')
        record.update(result, grasped=any(r['grasped'] for r in scalar_rows),
            minimum_reach_m=min(r['reach_m'] for r in scalar_rows))
    except Exception as error:
        record.update(status='error', error=str(error), traceback=traceback.format_exc())
    finally:
        if writer is not None:
            try: writer.close()
            except Exception as error: record['video_finalize_error'] = str(error)
        if scene is not None:
            try: scene.environment.close()
            except Exception as error: record['scene_close_error'] = str(error)
        write_json(directory/'episode.json', record)
        if scalar_rows:
            write_csv(directory/'steps.csv', scalar_rows)
            try: plot_tracking(directory, scalar_rows)
            except Exception as error: write_json(directory/'plot-error.json', dict(error=str(error)))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'checkpoint', 'source-root', 'output', 'config'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    controls, policies, offline_rows = [], [], []
    config = json.loads(args.config.read_text())
    try:
        if not torch.cuda.is_available(): raise RuntimeError('Enable a Kaggle GPU for this full frozen policy')
        if config['checkpoint_sha256'] != 'da151b03703763f29bff407b246b52c8750fa7a232c076b25310d86812f71595':
            raise ValueError('This diagnostic intentionally pins the known notebook-08 baseline')
        if config['closed_loop_sampler_steps'] != 100: raise ValueError('Keep baseline deployment sampler fixed at 100')
        if config['offline_sampler_steps'] != [100, 20] or config['offline_indices'] != [0, 40, 80] or config['offline_draws'] != 1:
            raise ValueError('Keep the recorded paired diagnostic design unchanged')
        torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        write_json(args.output/'runtime.json', dict(python=sys.version, gpu=torch.cuda.get_device_name(0),
            packages={k: version(k) for k in ('torch', 'torchvision', 'robosuite', 'mujoco', 'numpy', 'h5py', 'diffusers', 'robomimic')},
            training_started=False, source_manifest_sha256=file_sha256(args.source_root/'source-manifest.json')))
        data_path = args.dataset/'can/ph/image_abs.hdf5'
        manifest = json.loads((args.dataset/'manifest.json').read_text())
        data_record = manifest['tasks']['can']; data_hash = file_sha256(data_path)
        if data_hash != data_record['sha256'] or data_path.stat().st_size != data_record['file_bytes']:
            raise ValueError('Dataset integrity mismatch')
        split_path = args.dataset/'splits/can.json'; split = json.loads(split_path.read_text())
        if (len(split['fit']) != 160 or len(set(split['fit'])) != 160 or len(split['validation']) != 40
                or len(set(split['validation'])) != 40 or set(split['fit']) & set(split['validation'])):
            raise ValueError('Expected the disjoint 160/40 split')
        demos = split['fit'][:3]
        if demos != ['demo_176', 'demo_152', 'demo_35']: raise ValueError('Different notebook-11 debug starts')
        checkpoint_hash = file_sha256(args.checkpoint)
        if checkpoint_hash != config['checkpoint_sha256']: raise ValueError('Not the verified notebook-08 best checkpoint')
        metadata_record = json.loads((args.checkpoint.parent/'checkpoints.json').read_text())['best']
        if metadata_record['sha256'] != checkpoint_hash or metadata_record['bytes'] != args.checkpoint.stat().st_size:
            raise ValueError('Checkpoint metadata integrity mismatch')
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        identity = state['identity']
        if state.get('kind') != 'ema_policy_weights' or identity != metadata_record['identity'] or identity['task'] != 'can':
            raise ValueError('Unexpected checkpoint kind or identity')
        expected = dict(source_data_sha256=data_hash, split_sha256=file_sha256(split_path),
                        source_manifest_sha256=file_sha256(args.source_root/'source-manifest.json'))
        if any(identity.get(k) != v for k, v in expected.items()): raise ValueError('Dataset/split/upstream identity mismatch')
        write_json(args.output/'checkpoint-provenance.json', dict(sha256=checkpoint_hash, bytes=args.checkpoint.stat().st_size,
            record=metadata_record, ema=True, precision='float32', closed_loop_sampler_steps=100,
            offline_sampler_steps=[100, 20], training_started=False))
        write_json(args.output/'inputs.json', dict(demos=demos, partition='fit', source_data_sha256=data_hash,
            full_legacy_scene_equivalence=False, controller_hidden_state_reconstructed=False,
            seed_order=[12000, 12001, 12002], purpose='debugging, not held-out evaluation'))
        with h5py.File(data_path, 'r') as file:
            metadata = json.loads(file['data'].attrs['env_args'])
            if metadata['env_name'] != 'PickPlaceCan': raise ValueError('Expected Can metadata')
            control_dir = args.output/'reference'; control_dir.mkdir()
            for i, demo in enumerate(demos):
                controls.append(one_demo(file, metadata, demo, 12000+i, control_dir, 400))
                write_json(args.output/'reference-controls.json', controls)
                print('CONTROL', demo, controls[-1]['status'], controls[-1].get('success'), flush=True)
            if not comparison_summary(controls, [], [], 3)['reference_controls_passed']:
                raise RuntimeError('Successful matched reference controls are required before policy inference')
            print('Loading frozen baseline EMA policy; no optimizer or training', flush=True)
            policy = build_policy(args.source_root, 'can', state['ema'], torch.device('cuda:0'))
            policy.eval().requires_grad_(False); del state; gc.collect(); torch.cuda.empty_cache()
            parameter_count = sum(p.numel() for p in policy.parameters())
            write_json(args.output/'loaded-policy.json', dict(parameter_count=parameter_count, training=False,
                requires_grad_count=sum(p.requires_grad for p in policy.parameters()), precision='float32', device='cuda:0'))
            offline_comparison(file, metadata, demos, policy, args.output, config, offline_rows)
            for i, demo in enumerate(demos):
                policies.append(policy_episode(file, metadata, demo, 12000+i, policy, args.output, 100))
                summary = comparison_summary(controls, policies, offline_rows)
                write_json(args.output/'summary.json', summary)
                print('RESULT', demo, policies[-1]['status'], policies[-1].get('success'), flush=True)
    except Exception as error:
        write_json(args.output/'process-error.json', dict(error=str(error), traceback=traceback.format_exc()))
        raise
    finally:
        summary = comparison_summary(controls, policies, offline_rows)
        write_json(args.output/'summary.json', summary)
        try: write_comparison_report(args.output, summary, offline_rows)
        except Exception as error: write_json(args.output/'report-error.json', dict(error=str(error), traceback=traceback.format_exc()))
        print('FINAL STATUS:', summary['status'], '; no training started', flush=True)


if __name__ == '__main__': main()
