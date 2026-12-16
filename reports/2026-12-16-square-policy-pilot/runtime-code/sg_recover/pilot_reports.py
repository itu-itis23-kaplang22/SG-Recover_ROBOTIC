"""CPU-only pilot table/figure rendering, independent of policy execution."""
import numpy as np
from sg_recover.policy_pilot import summarize_pilot_episodes
from sg_recover.training_records import write_csv


def write_reports(output, episodes, planned):
    import matplotlib
    matplotlib.use('Agg')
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
            yerr=np.maximum(0., np.array([rates-np.array([r['wilson_95_low'] for r in task_rows]),
                           np.array([r['wilson_95_high'] for r in task_rows])-rates])),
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
