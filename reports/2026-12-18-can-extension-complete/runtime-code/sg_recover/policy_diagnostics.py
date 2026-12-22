"""CPU-side physical metrics for frozen-policy recorded-observation diagnostics."""
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

from sg_recover.training_data import decode_actions, normalize


def select_windows(view, count):
    """One phase window per distinct trajectory, with deterministic coverage."""
    demos = list(dict.fromkeys(item[0] for item in view.indices))
    if not 1 <= count <= len(demos):
        raise ValueError('Request one or more distinct trajectories within partition size')
    selected = []
    for rank, demo_index in enumerate(np.linspace(0, len(demos)-1, count, dtype=int)):
        demo = demos[int(demo_index)]
        indices = [i for i, item in enumerate(view.indices) if item[0] == demo]
        phase = float(np.linspace(.15, .85, count)[rank]) if count > 1 else .5
        index = indices[round(phase*(len(indices)-1))]
        selected.append(dict(window_index=index, demo=demo, start=view.indices[index][1],
                             requested_phase=phase, partition=view.partition))
    return selected


def action_errors(prediction, reference, parameters):
    """Per-offset errors; full horizon retained, deployment offsets marked explicitly."""
    prediction, reference = np.asarray(prediction), np.asarray(reference)
    if prediction.shape != (16, 10) or reference.shape != (16, 10):
        raise ValueError('Expected full (16,10) prediction and reference')
    actual, expected = decode_actions(prediction), decode_actions(reference)
    angular = np.rad2deg((Rotation.from_rotvec(actual[:, 3:6]) *
                         Rotation.from_rotvec(expected[:, 3:6]).inv()).magnitude())
    squared = (normalize(prediction, parameters)-normalize(reference, parameters))**2
    rows = []
    for offset in range(16):
        target_grip = float(expected[offset, 6])
        predicted_grip = float(actual[offset, 6])
        rows.append(dict(offset=offset, executed=1 <= offset < 9,
            position_error_m=float(np.linalg.norm(actual[offset, :3]-expected[offset, :3])),
            rotation_error_deg=float(angular[offset]),
            gripper_absolute_error=float(abs(predicted_grip-target_grip)),
            target_gripper=target_grip, predicted_gripper=predicted_grip,
            gripper_class='closing' if target_grip > 1e-6 else 'opening' if target_grip < -1e-6 else 'neutral',
            gripper_sign_correct=None if abs(target_grip) <= 1e-6 else int(np.sign(predicted_grip)==np.sign(target_grip)),
            normalized_mse=float(squared[offset].mean()),
            normalized_position_mse=float(squared[offset, :3].mean()),
            normalized_rotation_mse=float(squared[offset, 3:9].mean()),
            normalized_gripper_mse=float(squared[offset, 9])))
    return rows


def aggregate_errors(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['task'], row['partition'], row['method'], 'executed' if row['executed'] else 'unexecuted'].append(row)
    result = []
    fields = ('position_error_m', 'rotation_error_deg', 'gripper_absolute_error', 'normalized_mse',
              'normalized_position_mse', 'normalized_rotation_mse', 'normalized_gripper_mse')
    for (task, partition, method, offsets), values in sorted(groups.items()):
        signs = [v['gripper_sign_correct'] for v in values if v['gripper_sign_correct'] is not None]
        row = dict(task=task, partition=partition, method=method, offsets=offsets,
                   action_samples=len(values), windows=len({v['window_index'] for v in values}),
                   gripper_non_neutral_count=len(signs), gripper_sign_accuracy=float(np.mean(signs)) if signs else None)
        row.update({name: float(np.mean([v[name] for v in values])) for name in fields})
        for grip in ('closing', 'opening'):
            chosen = [v['gripper_sign_correct'] for v in values if v['gripper_class']==grip]
            row[grip+'_count'] = len(chosen)
            row[grip+'_sign_accuracy'] = float(np.mean(chosen)) if chosen else None
        result.append(row)
    return result


def render_diagnostics(output, rows, summary):
    """Render useful tables/plots without importing a training framework."""
    import base64
    import html
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sg_recover.training_records import write_csv, write_json
    output.mkdir(parents=True, exist_ok=True)
    figures = output/'figures'; figures.mkdir(exist_ok=True)
    aggregates = aggregate_errors(rows)
    write_csv(output/'action-errors.csv', rows)
    write_csv(output/'metrics.csv', aggregates)
    write_json(output/'summary.json', summary)
    selected = [r for r in aggregates if r['offsets']=='executed']
    if selected:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, key, title in zip(axes,
                ('position_error_m', 'rotation_error_deg', 'gripper_absolute_error'),
                ('Position error (m)', 'Rotation error (degrees)', 'Gripper absolute error')):
            labels = [r['task']+'/'+r['partition']+'/'+r['method'] for r in selected]
            ax.barh(labels, [r[key] for r in selected]); ax.set_title(title)
            ax.grid(axis='x', alpha=.2)
        fig.suptitle('Recorded-observation diagnostics: executed offsets 1–8; lower is better')
        fig.tight_layout(); fig.savefig(figures/'physical-errors.png', dpi=140)
        fig.savefig(figures/'physical-errors.svg'); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, task in zip(axes, ('can', 'square')):
            for partition in ('fit', 'validation'):
                values = [r for r in rows if r['task']==task and r['partition']==partition and r['method']=='policy']
                if not values: continue
                offsets = sorted({r['offset'] for r in values})
                means = [np.mean([r['position_error_m'] for r in values if r['offset']==i]) for i in offsets]
                ax.plot(offsets, means, marker='o', label=partition)
            ax.axvspan(1, 8, color='green', alpha=.1)
            ax.set(title=task, xlabel='Full horizon offset', ylabel='Mean position error (m)'); ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(figures/'position-by-horizon.png', dpi=150)
        fig.savefig(figures/'position-by-horizon.svg'); plt.close(fig)
    lines = ['# Frozen-policy recorded-observation diagnostic', '',
        'Status: '+summary['status'], '',
        'No policy training, simulator rollout, recovery or task-success measurement is performed.',
        'Metrics compare generated plans with one demonstrated behavior; alternate valid plans can differ.',
        'Each validation/fit window is selected from a distinct trajectory. The small diagnostic sample is not a benchmark.',
        'Fit-mean and previous-demonstrator-target references are diagnostic controls, not learned policies.',
        'Closing/opening refer to the recorded command sign, not measured actuator or contact state.', '',
        '| Task | Partition | Method | Position (m) | Rotation (deg) | Grip abs. error | Grip sign agreement |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for r in selected:
        accuracy = 'n/a' if r['gripper_sign_accuracy'] is None else f"{r['gripper_sign_accuracy']:.3f}"
        lines.append(f"| {r['task']} | {r['partition']} | {r['method']} | {r['position_error_m']:.5f} | {r['rotation_error_deg']:.2f} | {r['gripper_absolute_error']:.4f} | {accuracy} |")
    lines += ['', '## Interpretation', '',
        'Poor fit-window predictions call for loading/normalization/inference checks and a controlled learning check. '
        'A fit/validation gap motivates a training/generalization investigation. Reasonable recorded-observation '
        'predictions with failed live behavior motivate scene/control and closed-loop analysis. These explanations can coexist.',
        'Do not infer grasp success, recovery benefit or a need for a particular training duration from these errors alone.',
        'Predictions and raw metric rows are retained; two stochastic samples are both reported, without ground-truth-based candidate selection.', '']
    for path in sorted(figures.glob('*.png')):
        lines.append(f'![{path.stem}](figures/{path.name})')
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    parts = ['<!doctype html><meta charset="utf-8"><title>Frozen policy diagnostic</title>',
             '<style>body{font:16px system-ui;max-width:1250px;margin:30px auto}img{max-width:100%}pre{white-space:pre-wrap}</style>',
             '<pre>'+html.escape('\n'.join(s for s in lines if not s.startswith('![')))+'</pre>']
    for path in sorted(figures.glob('*.png')):
        parts.append('<h2>'+html.escape(path.stem)+'</h2><img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">')
    (output/'report.html').write_text('\n'.join(parts), encoding='utf-8')
