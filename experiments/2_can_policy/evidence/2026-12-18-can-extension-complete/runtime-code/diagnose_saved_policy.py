"""Diagnose frozen predictions on recorded fit/held-out images, without simulation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import time
import traceback

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from evaluate_policy_pilot import load_policy
from sg_recover.policy_pilot import validate_training_artifacts
from sg_recover.policy_diagnostics import action_errors, render_diagnostics, select_windows
from sg_recover.training_data import DemonstrationWindows, RGB_KEYS, encode_actions, decode_actions, normalize
from sg_recover.training_records import file_sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'dataset', 'artifacts', 'source-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output; output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text())
    if config != dict(tasks=['can', 'square'], validation_windows=4, fit_windows=2,
                      prediction_seeds=[31001, 31002], mixed_precision=True):
        raise ValueError('Use the bounded diagnostic configuration')
    if not torch.cuda.is_available(): raise RuntimeError('Enable a GPU accelerator')
    sys.path.insert(0, str(args.source_root))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    write_json(output/'config.json', config)
    write_json(output/'runtime.json', dict(gpu=torch.cuda.get_device_name(0),
        packages={key: version(key) for key in ('torch', 'torchvision', 'numpy', 'h5py', 'scipy', 'robomimic', 'diffusers')},
        runner_sha256=file_sha256(__file__), loader_sha256=file_sha256(Path(__file__).with_name('evaluate_policy_pilot.py')),
        metrics_sha256=file_sha256(Path(__file__).parent/'sg_recover/policy_diagnostics.py'),
        dataset_images_flipped=False, training_started=False, simulator_started=False))
    summary = dict(kind='recorded_observation_policy_diagnostic', status='running',
        training_started=False, simulator_started=False, planned_predictions=24, completed_predictions=0,
        recovery_enabled=False, task_success_measured=False, verified_artifacts={})
    rows = []; selections = {}; started = time.perf_counter()
    figures = output/'figures'; figures.mkdir()
    try:
        artifacts = validate_training_artifacts(args.artifacts)
        # Fail before inference if any attached identity is wrong.
        for task in config['tasks']:
            record = artifacts[task]['record']; identity = record['identity']
            required = {Path(artifacts[task]['path']): record['sha256'],
                args.dataset/task/'ph/image_abs.hdf5': identity['source_data_sha256'],
                args.dataset/'splits'/f'{task}.json': identity['split_sha256'],
                args.artifacts/task/'normalizer.json': identity['normalizer_sha256'],
                args.source_root/'source-manifest.json': identity['source_manifest_sha256']}
            for path, digest in required.items():
                if file_sha256(path) != digest: raise ValueError(f'{task}: identity mismatch: {path.name}')
            summary['verified_artifacts'][task] = dict(checkpoint_sha256=record['sha256'], training_step=record['step'], identity=identity)
        write_json(output/'summary.json', summary)
        for task in config['tasks']:
            print(task, 'loading unchanged best EMA weights', flush=True)
            policy, identity = load_policy(args.source_root, task, artifacts[task]['path'])
            if identity != artifacts[task]['record']['identity']: raise ValueError('Checkpoint tensor identity mismatch')
            normalizer = json.loads((args.artifacts/task/'normalizer.json').read_text())
            fit = DemonstrationWindows(args.dataset, task, 'fit')
            if normalizer.get('fit_only') is not True or normalizer['fit_trajectories'] != fit.split['fit']:
                raise ValueError('Normalizer is not tied to the original fit-only split')
            write_json(output/f'{task}-normalizer.json', normalizer)
            # No validation actions enter this fit-only reference.
            with h5py.File(fit.path, 'r') as file:
                fit_actions = np.concatenate([file['data'][demo]['actions'][:] for demo in fit.split['fit']])
            mean_action = np.r_[fit_actions[:, :3].mean(0),
                Rotation.from_rotvec(fit_actions[:, 3:6]).mean().as_rotvec(), fit_actions[:, 6].mean()]
            mean_prediction = encode_actions(np.tile(mean_action, (16, 1)))
            write_json(output/f'{task}-fit-reference.json', dict(raw_action=mean_action.tolist(),
                fit_trajectories=fit.split['fit'], validation_used=False, rotation_mean='SO(3) chordal mean'))
            del fit_actions
            images = []
            for partition, count in (('validation', config['validation_windows']), ('fit', config['fit_windows'])):
                view = fit if partition == 'fit' else DemonstrationWindows(args.dataset, task, partition)
                chosen = select_windows(view, count); selections[task+'/'+partition] = chosen
                write_json(output/'selected-windows.json', selections)
                for selection in chosen:
                    sample = view[selection['window_index']]
                    obs = {key: torch.from_numpy(value[None]).to('cuda:0') for key,value in sample['obs'].items()}
                    # Check checkpoint normalizers against the original immutable fit record.
                    for key, value in dict(sample['obs'], action=sample['action']).items():
                        tensor = torch.from_numpy(value[None]).to('cuda:0')
                        actual = policy.normalizer[key].normalize(tensor).detach().cpu().numpy()[0]
                        expected = normalize(value, normalizer['parameters'][key])
                        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5,
                                                   err_msg='Loaded normalizer differs for '+key)
                    images.append((partition, selection, sample))
                    common = dict(task=task, partition=partition, window_index=selection['window_index'],
                                  demo=selection['demo'], start=selection['start'])
                    references = [('fit_mean', mean_prediction),
                        ('previous_demo_target', np.repeat(sample['action'][:1], 16, axis=0))]
                    for method, prediction in references:
                        for row in action_errors(prediction, sample['action'], normalizer['parameters']['action']):
                            rows.append(dict(common, method=method, prediction_seed=-1, inference_seconds=0., **row))
                    for seed in config['prediction_seeds']:
                        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                        policy.reset(); policy.global_eps = None
                        torch.cuda.synchronize(); tick = time.perf_counter()
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=config['mixed_precision']):
                            predicted = policy.predict_action(obs)['action_pred']
                        torch.cuda.synchronize(); seconds = time.perf_counter()-tick
                        prediction = predicted.float().cpu().numpy()[0]
                        log = dict(common, prediction_seed=seed, inference_seconds=seconds,
                            selection=selection, prediction=prediction.tolist(), reference=sample['action'].tolist())
                        with (output/'predictions.jsonl').open('a') as stream:
                            stream.write(json.dumps(log, allow_nan=False)+'\n')
                        for row in action_errors(prediction, sample['action'], normalizer['parameters']['action']):
                            rows.append(dict(common, method='policy', prediction_seed=seed, inference_seconds=seconds, **row))
                        summary['completed_predictions'] += 1
                        write_json(output/'summary.json', summary)
                        print(task, partition, selection['demo'], 'seed', seed,
                              f"prediction {summary['completed_predictions']}/24", flush=True)
                        if seed == config['prediction_seeds'][0]:
                            plot_window(figures, task, partition, selection, sample['action'], prediction)
            plot_cameras(figures, task, images)
            del policy; gc.collect(); torch.cuda.empty_cache()
        summary['status'] = 'completed_diagnostic'
    except Exception as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        summary['elapsed_seconds'] = time.perf_counter()-started
        write_json(output/'summary.json', summary)
        render_diagnostics(output, rows, summary)


def plot_window(figures, task, partition, selection, reference, prediction):
    import matplotlib.pyplot as plt
    actual, expected = decode_actions(prediction), decode_actions(reference)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for dim, label in enumerate(('x', 'y', 'z')):
        axes[0].plot(expected[:, dim], label='demo '+label)
        axes[0].plot(actual[:, dim], '--', label='model '+label)
    angles = np.rad2deg((Rotation.from_rotvec(actual[:, 3:6])*Rotation.from_rotvec(expected[:, 3:6]).inv()).magnitude())
    axes[1].plot(angles); axes[1].set_title('Rotation geodesic error (degrees)')
    axes[2].plot(expected[:, 6], label='demonstration'); axes[2].plot(actual[:, 6], '--', label='prediction')
    axes[0].set_title('Absolute position targets (m)'); axes[0].legend(fontsize=7)
    axes[2].set_title('Raw gripper command'); axes[2].legend()
    for ax in axes:
        ax.axvspan(1, 8, color='green', alpha=.1); ax.set_xlabel('Horizon offset'); ax.grid(alpha=.2)
    fig.suptitle(f"{task}/{partition}/{selection['demo']} start={selection['start']}")
    fig.tight_layout(); fig.savefig(figures/f"{task}-{partition}-{selection['demo']}-actions.png", dpi=130); plt.close(fig)


def plot_cameras(figures, task, images):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(images), 2, figsize=(6, 2.4*len(images)), squeeze=False)
    for row, (partition, selection, sample) in enumerate(images):
        for column, key in enumerate(RGB_KEYS):
            axes[row,column].imshow(np.moveaxis(sample['obs'][key][-1], 0, -1))
            axes[row,column].set_title(f"{partition}/{selection['demo']} {key}", fontsize=7); axes[row,column].axis('off')
    fig.suptitle(task+': stored RGB exactly as supplied to policy; no row flip')
    fig.tight_layout(); fig.savefig(figures/f'{task}-recorded-observations.png', dpi=130); plt.close(fig)


if __name__ == '__main__':
    main()
