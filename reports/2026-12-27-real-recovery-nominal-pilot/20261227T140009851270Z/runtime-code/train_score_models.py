"""Fit logpZO and RND on one frozen policy's fit-only demonstration features.

One task per process, so two GPUs can fit Can and Square concurrently.
Validation windows never update weights; they give held-out losses/scores.
Sanity controls (feature-shuffled observations, mismatched observation/action
pairs) check that the scores react to broken structure. They are NOT failure
detection results: those need calibrated live rollouts.
"""
import argparse
import csv
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from sg_recover.training_data import DemonstrationWindows
from sg_recover.training_records import file_sha256, write_json

DEFAULT_CONFIG = dict(epochs=200, batch_size=128, learning_rate=1e-4, seed=1103,
                      mixed_precision=True, feature_batch_size=64, workers=2)


def verify_policy(dataset, policy_dir, source_root, task):
    """Full hashes of the frozen policy and the data/source it was trained on."""
    record = json.loads((policy_dir/'checkpoints.json').read_text())['best']
    if record.get('kind') != 'ema_policy_weights' or record['identity']['task'] != task:
        raise ValueError('Expected the best EMA evaluation checkpoint for '+task)
    identity = record['identity']
    required = {policy_dir/'best.pt': record['sha256'],
                dataset/task/'ph/image_abs.hdf5': identity['source_data_sha256'],
                dataset/'splits'/f'{task}.json': identity['split_sha256'],
                source_root/'source-manifest.json': identity['source_manifest_sha256']}
    for path, digest in required.items():
        if file_sha256(path) != digest:
            raise ValueError(f'{task}: identity mismatch: {path}')
    return record


@torch.no_grad()
def extract(policy, dataset, task, partition, config, device):
    from sg_recover.scores import encode_observations
    windows = DemonstrationWindows(dataset, task, partition)
    loader = torch.utils.data.DataLoader(windows, batch_size=config['feature_batch_size'],
                                         shuffle=False, num_workers=config['workers'])
    features, actions, provenance = [], [], []
    for batch in loader:
        obs = {key: value.to(device) for key, value in batch['obs'].items()}
        features.append(encode_observations(policy, obs).cpu())
        actions.append(policy.normalizer['action'].normalize(batch['action'].to(device)).float().cpu())
        provenance += [dict(demo=d, start=int(s)) for d, s in zip(batch['provenance']['demo'], batch['provenance']['start'])]
    features, actions = torch.cat(features), torch.cat(actions)
    if not (torch.isfinite(features).all() and torch.isfinite(actions).all()):
        raise FloatingPointError(f'{task}/{partition}: non-finite features or actions')
    return dict(features=features, actions=actions, provenance=provenance, trajectories=windows.split[partition])


def batched(function, *tensors, size=1024):
    with torch.no_grad():
        return torch.cat([function(*(t[i:i+size] for t in tensors)).float().cpu()
                          for i in range(0, len(tensors[0]), size)])


def held_out_loss(loss, tensors, seed, device, size=1024):
    # Fixed noise/time draws make epochs comparable without touching the training RNG.
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            values = [float(loss(*(t[i:i+size] for t in tensors)))*len(tensors[0][i:i+size])
                      for i in range(0, len(tensors[0]), size)]
    return sum(values)/len(tensors[0])


def fit(name, model, fit_tensors, val_tensors, config, device, log):
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config['learning_rate'])
    amp = config['mixed_precision'] and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    generator = torch.Generator(device='cpu').manual_seed(config['seed'])
    count = len(fit_tensors[0]); started = time.perf_counter()
    for epoch in range(1, config['epochs']+1):
        model.train(); total, skipped = 0., 0
        for index in torch.randperm(count, generator=generator).split(config['batch_size']):
            index = index.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = model.loss(*(t[index] for t in fit_tensors))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{name}: non-finite loss at epoch {epoch}')
            scale = scaler.get_scale()
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            skipped += scaler.get_scale() < scale  # fp16 gradient overflow: this update was not applied
            total += float(loss.detach())*len(index)
        model.eval()
        row = dict(model=name, epoch=epoch, train_loss=total/count,
                   validation_loss=held_out_loss(model.loss, val_tensors, config['seed']+epoch, device),
                   skipped_updates=skipped, elapsed_seconds=time.perf_counter()-started)
        log(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == config['epochs']:
            print(f"{name} epoch {epoch}/{config['epochs']} train {row['train_loss']:.5f} "
                  f"validation {row['validation_loss']:.5f} ({row['elapsed_seconds']:.0f}s)", flush=True)
    model.requires_grad_(False)
    return time.perf_counter()-started


def describe(values):
    values = np.asarray(values, float)
    return dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), max=float(values.max()))


def plot(output, rows, scores):
    import matplotlib.pyplot as plt
    figures = output/'figures'; figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for axis, name in zip(axes, ('logpzo', 'rnd')):
        selected = [r for r in rows if r['model'] == name]
        epochs = [r['epoch'] for r in selected]
        axis.plot(epochs, [r['train_loss'] for r in selected], label='fit (training)')
        axis.plot(epochs, [r['validation_loss'] for r in selected], label='validation (held out)')
        axis.set_yscale('log'); axis.set_xlabel('epoch'); axis.set_title(name+' loss'); axis.legend()
    fig.tight_layout(); fig.savefig(figures/'losses.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for axis, name in zip(axes, ('logpzo', 'rnd')):
        groups = {k.split('/', 1)[1]: v for k, v in scores.items() if k.startswith(name+'/')}
        high = np.quantile(np.concatenate(list(groups.values())), .995)
        for label, values in groups.items():
            axis.hist(np.clip(values, None, high), bins=80, alpha=.5, density=True, label=label)
        axis.set_xlabel('score (higher = less like successful demonstrations)'); axis.set_title(name); axis.legend()
    fig.tight_layout(); fig.savefig(figures/'score-distributions.png', dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'policy-dir', 'source-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--task', choices=('can', 'square'), required=True)
    parser.add_argument('--config', type=Path, help='JSON overriding DEFAULT_CONFIG keys')
    parser.add_argument('--device', default='cuda:0', help='cpu is only for local checks')
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root))
    from sg_recover.fast_policy import build_policy
    from sg_recover import scores as score_module
    from sg_recover.scores import build_scores, policy_settings, save_bundle, auroc, UPSTREAM_COMMIT, DOWN_DIMS
    config = dict(DEFAULT_CONFIG, **(json.loads(args.config.read_text()) if args.config else {}))
    if set(config) != set(DEFAULT_CONFIG):
        raise ValueError('Unknown score configuration keys: '+str(sorted(set(config)-set(DEFAULT_CONFIG))))
    output = args.output/args.task; output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('Enable a GPU accelerator')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    write_json(output/'config.json', config)
    write_json(output/'runtime.json', dict(device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        packages={k: version(k) for k in ('torch', 'numpy', 'h5py', 'diffusers', 'robomimic')},
        trainer_sha256=file_sha256(__file__), scores_sha256=file_sha256(score_module.__file__),
        upstream_score_commit=UPSTREAM_COMMIT))
    summary = dict(kind='score_model_fit', task=args.task, status='verifying', validation_used_for_fitting=False,
                   failure_detection_measured=False, robot_rollouts=False)
    rows = []
    def log(row):
        rows.append(row)
        with (output/'training.csv').open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if len(rows) == 1: writer.writeheader()
            writer.writerow(row)
    started = time.perf_counter()
    try:
        record = verify_policy(args.dataset, args.policy_dir, args.source_root, args.task)
        summary.update(status='extracting_features', policy_checkpoint_sha256=record['sha256'], policy_step=record['step'])
        write_json(output/'summary.json', summary)
        state = torch.load(args.policy_dir/'best.pt', map_location='cpu', weights_only=True)
        if state.get('kind') != 'ema_policy_weights' or state['identity'] != record['identity']:
            raise ValueError('Checkpoint tensor identity mismatch')
        settings = summary['policy_settings'] = policy_settings(state.get('config', {}))
        policy = build_policy(args.source_root, args.task, state['ema'], device); del state
        policy.eval().requires_grad_(False)
        tick = time.perf_counter()
        data = {partition: extract(policy, args.dataset, args.task, partition, config, device)
                for partition in ('fit', 'validation')}
        if set(data['fit']['trajectories']) & set(data['validation']['trajectories']):
            raise ValueError('Fit and validation trajectories overlap')
        summary['feature_seconds'] = time.perf_counter()-tick
        torch.save({p: dict(features=d['features'], actions=d['actions']) for p, d in data.items()}, output/'features.pt')
        write_json(output/'feature-windows.json', {p: d['provenance'] for p, d in data.items()})
        feature_dim, action_dim = data['fit']['features'].shape[1], data['fit']['actions'].shape[2]
        summary.update(windows={p: len(d['provenance']) for p, d in data.items()}, feature_dim=feature_dim,
                       action_dim=action_dim, horizon=data['fit']['actions'].shape[1], features_sha256=file_sha256(output/'features.pt'))
        del policy; gc.collect(); torch.cuda.empty_cache()

        fit_f, fit_a = (data['fit'][k].to(device) for k in ('features', 'actions'))
        val_f, val_a = (data['validation'][k].to(device) for k in ('features', 'actions'))
        logpzo, rnd = build_scores(feature_dim, action_dim, DOWN_DIMS, config['seed'])
        logpzo.to(device); rnd.to(device)
        summary['parameters'] = dict(logpzo=sum(p.numel() for p in logpzo.parameters()),
                                     rnd_predictor=sum(p.numel() for p in rnd.predictor.parameters()))
        summary['status'] = 'training'; write_json(output/'summary.json', summary)
        torch.manual_seed(config['seed'])
        summary['logpzo_seconds'] = fit('logpzo', logpzo, (fit_f,), (val_f,), config, device, log)
        summary['rnd_seconds'] = fit('rnd', rnd, (fit_a, fit_f), (val_a, val_f), config, device, log)
        bundle_identity = dict(task=args.task, policy_checkpoint_sha256=record['sha256'], policy_step=record['step'],
                               policy_identity=record['identity'], policy_settings=settings, features_sha256=summary['features_sha256'],
                               fit_trajectories=data['fit']['trajectories'], upstream_score_commit=UPSTREAM_COMMIT,
                               config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
        save_bundle(output/'score-models.pt', logpzo, rnd, bundle_identity,
                    dict(feature_dim=feature_dim, action_dim=action_dim, down_dims=list(DOWN_DIMS)))
        summary['score_models_sha256'] = file_sha256(output/'score-models.pt')

        # Held-out score behaviour and structure-breaking sanity controls.
        rng = np.random.default_rng(config['seed'])
        shuffled = val_f.clone()
        for column in range(feature_dim):
            shuffled[:, column] = val_f[torch.from_numpy(rng.permutation(len(val_f))).to(device), column]
        mismatch = torch.from_numpy(np.roll(rng.permutation(len(val_f)), 1)).to(device)
        scores = {'logpzo/fit': batched(logpzo, fit_f), 'logpzo/validation': batched(logpzo, val_f),
                  'logpzo/shuffled features': batched(logpzo, shuffled),
                  'rnd/fit': batched(rnd, fit_a, fit_f), 'rnd/validation': batched(rnd, val_a, val_f),
                  'rnd/mismatched pairs': batched(rnd, val_a, val_f[mismatch])}
        scores = {k: v.numpy() for k, v in scores.items()}
        np.savez_compressed(output/'scores.npz', **{k.replace('/', '__').replace(' ', '_'): v for k, v in scores.items()})
        summary['scores'] = {k: describe(v) for k, v in scores.items()}
        summary['auroc'] = {
            'logpzo validation vs fit (overfit check; 0.5 = none)': auroc(scores['logpzo/fit'], scores['logpzo/validation']),
            'logpzo shuffled vs validation (sanity; 1.0 = separates)': auroc(scores['logpzo/validation'], scores['logpzo/shuffled features']),
            'rnd validation vs fit (overfit check; 0.5 = none)': auroc(scores['rnd/fit'], scores['rnd/validation']),
            'rnd mismatched vs validation (sanity; 1.0 = separates)': auroc(scores['rnd/validation'], scores['rnd/mismatched pairs'])}
        plot(output, rows, scores)
        summary['status'] = 'completed_score_fit'
    except Exception as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        summary['elapsed_seconds'] = time.perf_counter()-started
        write_json(output/'summary.json', summary)
        print(json.dumps({k: summary.get(k) for k in ('task', 'status', 'auroc', 'elapsed_seconds')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
