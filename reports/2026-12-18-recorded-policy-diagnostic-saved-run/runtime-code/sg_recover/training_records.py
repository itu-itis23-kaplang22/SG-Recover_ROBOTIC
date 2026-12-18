"""Small training records and plots; importable without a training framework."""
import csv
import hashlib
import json
from pathlib import Path

ACTION_NAMES = ['x', 'y', 'z', 'r00', 'r01', 'r02', 'r10', 'r11', 'r12', 'gripper']


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def learning_rate(step, total, warmup, base):
    import math
    if total < 1 or step < 1 or step > total or not 0 <= warmup < total:
        raise ValueError('Invalid scheduler range')
    if step <= warmup:
        return base*step/max(1, warmup)
    progress = (step-warmup)/(total-warmup)
    return base*.5*(1+math.cos(math.pi*progress))


def plot_records(output, training, validation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    output = Path(output)
    output.mkdir(exist_ok=True)
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output/(name+'.png'), dpi=160)
        fig.savefig(output/(name+'.svg'))
        plt.close(fig)
    if training:
        steps = [r['step'] for r in training]
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fields = [('loss', 'Training flow-matching MSE'), ('gradient_norm', 'Gradient norm before clipping'),
                  ('learning_rate', 'Learning rate'), ('step_seconds', 'Optimizer-step time (s)'),
                  ('peak_gpu_allocated_gib', 'Peak allocated GPU memory (GiB)'), ('samples_per_second', 'Samples per second')]
        for ax, (field, title) in zip(axes.flat, fields):
            values = np.array([r[field] for r in training])
            ax.plot(steps, values, alpha=.6, linewidth=.8, marker='o' if len(steps) == 1 else None)
            width = min(25, len(values))
            if width > 1:
                ax.plot(steps[width-1:], np.convolve(values, np.ones(width)/width, mode='valid'))
            ax.set(title=title, xlabel='Optimizer step')
            ax.grid(alpha=.2)
        save(fig, 'training-dashboard')
    if validation:
        steps = [r['step'] for r in validation]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(steps, [r['ema_flow_mse'] for r in validation], marker='o')
        ax.set(xlabel='Optimizer step', ylabel='Fixed-noise held-out flow MSE', title='EMA validation; not task success')
        ax.grid(alpha=.2)
        save(fig, 'validation-loss')
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(ACTION_NAMES, [validation[-1]['mse_'+key] for key in ACTION_NAMES])
        ax.set(ylabel='Normalized flow MSE', title='Final held-out error by action component')
        save(fig, 'validation-components')
        horizon = output.parent/'validation-horizon.csv'
        if horizon.exists():
            with horizon.open(newline='') as file:
                rows = list(csv.DictReader(file))
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.bar([int(r['horizon_index']) for r in rows], [float(r['flow_mse']) for r in rows])
            ax.axvspan(.5, 8.5, alpha=.1, color='green')
            ax.set(xlabel='Action horizon index', ylabel='Normalized flow MSE', title='Held-out error over the 16-step horizon')
            save(fig, 'validation-horizon')


def render_report(output, manifest, training, validation):
    output = Path(output)
    write_csv(output/'training.csv', training)
    write_csv(output/'validation.csv', validation)
    plot_records(output/'figures', training, validation)
    rows = ['# Image flow-policy training record', '',
            'This is offline imitation learning. Validation losses and open-loop action errors are not manipulation success rates.', '',
            '| Field | Value |', '|---|---|']
    for key in ('task', 'status', 'completed_steps', 'parameter_count', 'device', 'elapsed_seconds'):
        rows.append(f'| {key} | {manifest.get(key, "pending")} |')
    rows += ['', '## Evidence', '',
             '- `training.csv`: every optimizer update, gradient norm, learning rate, timing and GPU memory.',
             '- `validation.csv`: fixed held-out windows/noise, EMA flow MSE and ten action-component errors.',
             '- `resume-test.json`: actual serialized checkpoint continuation comparison.',
             '- `checkpoints.json`: sizes, SHA-256, step and identities; last.pt is resumable, best.pt holds EMA evaluation weights.',
             '- `normalizer.json`, `config.json`, `manifest.json`: reproducibility and partition records.',
             '- `dataset-statistics.csv`, `figures/`: dataset summaries and camera/action visualizations.',
             '- `open-loop.csv`, when present: held-out action predictions compared with demonstrations.', '',
             '## Limits', '',
             'The original image encoder and flow network are used from a pinned upstream revision. The runtime, streaming loader, fit-only normalization, small-batch optimizer schedule and logging differ from the original training workspace. This is not an exact legacy reproduction.',
             'No simulator rollout success, recovery improvement, calibration coverage or failure-detection accuracy is inferred from these logs.', '']
    for path in sorted((output/'figures').glob('*.png')):
        rows.append(f'![{path.stem}](figures/{path.name})')
    (output/'report.md').write_text('\n'.join(rows)+'\n', encoding='utf-8')
    import base64
    import html
    parts = ['<!doctype html><meta charset="utf-8"><title>Image policy training record</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto}img{max-width:100%}pre{white-space:pre-wrap}</style>',
             '<h1>Image policy training record</h1><pre>'+html.escape('\n'.join(r for r in rows if not r.startswith('![')))+'</pre>']
    for path in sorted((output/'figures').glob('*.png')):
        parts.append('<h2>'+html.escape(path.stem)+'</h2><img src="data:image/png;base64,'+
                     base64.b64encode(path.read_bytes()).decode()+'">')
    (output/'report.html').write_text('\n'.join(parts), encoding='utf-8')
