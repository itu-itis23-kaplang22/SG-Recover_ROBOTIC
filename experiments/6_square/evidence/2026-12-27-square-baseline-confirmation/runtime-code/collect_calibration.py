"""Collect successful Can rollouts of the frozen policy and fit the logpZO alarm band.

The policy runs unmodified: no alarms, recovery or disturbances. Actions come
from the same ``FrozenScoreModels`` adapter that recovery uses, with the
engine's seeding, and logpZO is recorded at every replan.

Rollouts are used in SEED ORDER. Collection stops once the seeds finished
without a gap contain enough successes, so quick successes are not favoured.
The first half of the successes sets the band's shape, the second its width.
Failed rollouts are never used for fitting; they only give a first look at
how often and how early the alarm fires on ordinary policy failures.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('LP_NUM_THREADS', '1')

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from sg_recover.calibration import first_alarm, fit_running_band
from sg_recover.statistics import wilson
from sg_recover.training_records import file_sha256, write_csv, write_json

DEFAULT_CONFIG = dict(first_seed=20000, successes=200, maximum_attempts=320, hours=6., workers_per_gpu=2,
                      max_steps=400, execute=8, alpha=.05, minimum_active=20, example_videos=5)


def atomic_json(path, value):
    temporary = path.with_name(path.name+f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, allow_nan=False)+'\n'); os.replace(temporary, path)


def claim(output, config, worker):
    """Next seed nobody has started, or None. Creating the claim file is atomic across processes."""
    for seed in range(config['first_seed'], config['first_seed']+config['maximum_attempts']):
        if (output/'stop').exists(): return None
        try:
            with (output/'claims'/str(seed)).open('x') as file: file.write(str(worker))
            return seed
        except FileExistsError: continue
    return None


def finished_prefix(output, config):
    """Records from the first seed up to the first unfinished one."""
    records = []
    for seed in range(config['first_seed'], config['first_seed']+config['maximum_attempts']):
        path = output/'episodes'/f'seed-{seed}.json'
        if not path.is_file(): break
        records.append(json.loads(path.read_text()))
    return records


def enough(records, config):
    return sum(r['success'] for r in records) >= config['successes']


def episode(policy, models, metadata, seed, config, look, output):
    import imageio.v2 as imageio
    import torch
    from evaluate_policy_pilot import frame_panel
    from live_evaluator import seeded_scene
    from sg_recover.live_rollout import run_can_episode
    record = dict(seed=seed, status='error', success=False, scores=[], rnd=[])
    scene = writer = None; video = output/'videos'/f'seed-{seed}.mp4'
    try:
        scene = seeded_scene(metadata, seed, config['max_steps'], look)
        writer = imageio.get_writer(str(video), fps=5, codec='libx264', macro_block_size=1)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 1]))  # engine.run_episode, first attempt
        def predict(observations):
            values = {key: torch.from_numpy(value).to(policy.device) for key, value in observations.items()}
            record['scores'].append(models.detect(values))
            chunk = models.sample(values, 1, rng)
            record['rnd'].append(float(models.score(values, chunk)[0]))
            with torch.no_grad():
                return policy.normalizer['action'].unnormalize(torch.from_numpy(chunk).to(policy.device)).float().cpu().numpy()[0]
        result, _ = run_can_episode(scene, predict, max_steps=config['max_steps'], chunk=config['execute'],
                                    on_frame=lambda observation, step: writer.append_data(frame_panel(observation)))
        if not np.isfinite(record['scores']+record['rnd']).all(): raise FloatingPointError('Non-finite score')
        record.update(result, status='completed')
    except Exception as error:
        record.update(success=False, error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        print(record['traceback'], flush=True)
    finally:
        if writer is not None: writer.close()
        if scene is not None: scene.environment.close()
    if record['success'] and seed >= config['first_seed']+config['example_videos']: video.unlink(missing_ok=True)
    return record


def work(args, config):
    import h5py
    import torch
    from sg_recover.fast_policy import build_policy
    from sg_recover.scores import FrozenScoreModels
    torch.set_num_threads(1); device = torch.device(args.device)
    with h5py.File(args.dataset/'can/ph/image_abs.hdf5', 'r') as file:
        metadata = json.loads(file['data'].attrs['env_args'])
    policy = build_policy(args.source_root, 'can', torch.load(args.policy_dir/'best.pt', map_location='cpu', weights_only=True)['ema'], device)
    policy.eval().requires_grad_(False)
    digest = json.loads((args.output/'identity.json').read_text())['policy_checkpoint_sha256']
    models, identity = FrozenScoreModels.from_bundle(args.scores/'score-models.pt', policy, digest)
    while (seed := claim(args.output, config, args.worker)) is not None:
        record = dict(episode(policy, models, metadata, seed, config, identity['policy_settings']['demonstration_look'], args.output), worker=args.worker)
        atomic_json(args.output/'episodes'/f'seed-{seed}.json', record)


def abandon(output, worker):
    """A crashed worker must not leave a gap that blocks every later seed."""
    for path in (output/'claims').iterdir():
        target = output/'episodes'/f'seed-{path.name}.json'
        if path.read_text() == str(worker) and not target.exists():
            atomic_json(target, dict(seed=int(path.name), status='error', success=False, scores=[], rnd=[], worker=worker, error='Worker process ended'))


def collect(args, config, devices):
    output, started = args.output, time.perf_counter()
    logs, processes = [], []
    for worker in range(config['workers_per_gpu']*len(devices)):
        logs.append((output/f'worker-{worker}.log').open('w'))
        processes.append(subprocess.Popen([sys.executable, __file__, '--worker', str(worker), '--device', devices[worker % len(devices)],
            *(str(x) for name in ('dataset', 'policy_dir', 'scores', 'source_root', 'output') for x in ('--'+name.replace('_', '-'), getattr(args, name)))],
            stdout=logs[-1], stderr=subprocess.STDOUT))
    reported, reason = -1, None
    try:
        while True:
            ended = [p.poll() is not None for p in processes]
            for worker, over in enumerate(ended):
                if over: abandon(output, worker)
            records = finished_prefix(output, config)
            if len(records)//10 != reported:
                reported = len(records)//10
                print(f"{len(records)} attempts, {sum(r['success'] for r in records)} successes, {sum(r['status'] == 'error' for r in records)} errors, "
                      f"{(time.perf_counter()-started)/60:.0f} min", flush=True)
            if enough(records, config): reason = 'enough_successes'
            elif time.perf_counter()-started > config['hours']*3600: reason = 'time_limit'
            elif all(ended): reason = 'attempt_limit' if len(records) == config['maximum_attempts'] else 'workers_ended'
            if reason: break
            time.sleep(2)
    finally:
        (output/'stop').touch()
        for process in processes:
            try: process.wait(600)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
        for log in logs: log.close()
    return finished_prefix(output, config), reason, time.perf_counter()-started


def used_records(records, config):
    """Records up to the last success needed; later seeds only finished because workers overlap."""
    total = 0
    for index, record in enumerate(records):
        total += record['success']
        if total == config['successes']: return records[:index+1]
    return records


def calibrate(records, config):
    successes = [r for r in records if r['success']]
    failures = [r for r in records if r['status'] == 'completed' and not r['success']]
    half = len(successes)//2
    shape, quantile = successes[:half], successes[half:2*half]
    band, supported = fit_running_band([r['scores'] for r in shape], [r['scores'] for r in quantile], replans=-(-config['max_steps']//config['execute']),
                                       execute=config['execute'], alpha=config['alpha'], minimum_active=config['minimum_active'])
    alarms = {r['seed']: first_alarm(band, r['scores'], config['execute']) for r in failures}
    steps = [a*config['execute'] for a in alarms.values() if a is not None]
    completed = [r for r in records if r['status'] == 'completed']
    lengths = [r['control_steps'] for r in successes]
    summary = dict(status='completed_calibration' if len(successes) == config['successes'] else 'partial_calibration',
        attempts=len(records), errors=len(records)-len(completed), successes=len(successes), failures=len(failures),
        success_rate=len(successes)/len(completed), success_rate_wilson_95=wilson([r['success'] for r in completed]),
        shape_seeds=[r['seed'] for r in shape], quantile_seeds=[r['seed'] for r in quantile],
        band_quantile=band.quantile if np.isfinite(band.quantile) else None, alpha=config['alpha'],
        supported_control_steps=supported*config['execute'],
        success_steps=dict(median=float(np.median(lengths)), p95=float(np.quantile(lengths, .95)), max=max(lengths)),
        failed_rollouts=dict(count=len(failures), alarmed=len(steps), median_first_alarm_step=float(np.median(steps)) if steps else None,
            alarmed_within_supported_steps=sum(s < supported*config['execute'] for s in steps),
            note='Ordinary policy failures only; not used for fitting. Detector accuracy needs separate rollouts.'),
        mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in completed])))
    return band, summary, alarms


def plot(path, band, records, supported_steps, execute):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    steps = np.arange(len(band.mean)); upper = band.mean+band.quantile*band.scale
    for axis, wanted, title, colour in zip(axes, (True, False), ('Successful rollouts', 'Failed rollouts (not used for fitting)'), ('tab:blue', 'tab:red')):
        for record in records:
            if record['status'] == 'completed' and record['success'] == wanted:
                axis.plot(np.arange(len(record['scores']))*execute, record['scores'], color=colour, alpha=.15, lw=.8)
        axis.plot(steps, band.mean, color='black', lw=1.5, label='mean'); axis.plot(steps, upper, color='black', ls='--', lw=1.5, label='alarm threshold')
        axis.axvline(supported_steps, color='grey', ls=':', label='last step with enough rollouts')
        axis.set(title=title, xlabel='control step', yscale='log'); axis.legend(fontsize=8)
    axes[0].set_ylabel('logpZO score'); figure.tight_layout(); figure.savefig(path, dpi=150); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'policy-dir', 'scores', 'source-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--config', type=Path); parser.add_argument('--device', help='One worker device (internal)')
    parser.add_argument('--devices', default='cuda:0,cuda:1'); parser.add_argument('--worker', type=int)
    args = parser.parse_args(); sys.path.insert(0, str(args.source_root))
    if args.worker is not None:
        return work(args, json.loads((args.output/'config.json').read_text()))
    from train_score_models import verify_policy
    from sg_recover.scores import load_bundle
    config = dict(DEFAULT_CONFIG, **(json.loads(args.config.read_text()) if args.config else {}))
    if set(config) != set(DEFAULT_CONFIG): raise ValueError('Unknown calibration configuration keys')
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ('claims', 'episodes', 'videos'): (args.output/name).mkdir()
    policy = verify_policy(args.dataset, args.policy_dir, args.source_root, 'can')
    settings = load_bundle(args.scores/'score-models.pt', policy['sha256'])[2]['policy_settings']
    identity = dict(policy_checkpoint_sha256=policy['sha256'], policy_step=policy['step'], score_models_sha256=file_sha256(args.scores/'score-models.pt'),
                    policy_settings=settings, collector_sha256=file_sha256(__file__))
    write_json(args.output/'config.json', config); write_json(args.output/'identity.json', identity)
    records, reason, seconds = collect(args, config, args.devices.split(','))
    records = used_records(records, config)
    write_csv(args.output/'episodes.csv', [{k: r.get(k) for k in ('seed', 'status', 'success', 'grasped', 'lifted', 'control_steps', 'termination', 'wall_seconds', 'inference_seconds')} for r in records])
    summary = dict(kind='can_calibration', identity=identity, stop_reason=reason, collection_seconds=seconds, attempts=len(records), successes=sum(r['success'] for r in records))
    try:
        band, fitted, alarms = calibrate(records, config)
        summary.update(fitted); band.save(args.output/'band.npz'); summary['band_sha256'] = file_sha256(args.output/'band.npz')
        write_json(args.output/'failed-rollout-alarms.json', {str(k): None if v is None else v*config['execute'] for k, v in alarms.items()})
        plot(args.output/'band.png', band, records, summary['supported_control_steps'], config['execute'])
    except Exception as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    write_json(args.output/'summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith('_seeds')}, indent=1), flush=True)
    return int(summary['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
