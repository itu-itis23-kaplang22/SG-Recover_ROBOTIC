"""NumPy-only contracts for the frozen-policy matched-start diagnosis."""
from pathlib import Path
import html
import json

import numpy as np
from scipy.spatial.transform import Rotation

from sg_recover.policy_pilot import ObservationHistory
from sg_recover.training_data import RGB_KEYS, LOWDIM_SHAPES, decode_actions, executed_chunk
from sg_recover.training_records import write_csv, write_json


def stored_history(trajectory, index):
    """Observations [index-1,index], with endpoint padding at the first frame."""
    history = ObservationHistory(raw_image_convention='opencv')
    for i in (max(0, index-1), index):
        history.append({key: trajectory['obs'][key][i] for key in (*RGB_KEYS, *LOWDIM_SHAPES)})
    return history.batch()


def paired_inputs(stored, live_frames):
    """Factorial controls: RGB-only change, then low-dimensional observations too."""
    if len(live_frames) != 2:
        raise ValueError('Two matched live frames are required')
    history = ObservationHistory()
    for frame in live_frames:
        history.append(frame)
    live = history.batch()
    rgb_only = {key: (live[key] if key in RGB_KEYS else value.copy()) for key, value in stored.items()}
    return dict(stored=stored, live_rgb=rgb_only, live_all=live)


def action_metrics(prediction, reference):
    """Physical errors, never an MSE between unrelated rotation representations."""
    predicted = decode_actions(prediction)
    reference = np.asarray(reference, dtype=float)
    if predicted.shape != (16, 7) or reference.shape != (16, 7) or not np.isfinite(reference).all():
        raise ValueError('Expected sixteen finite physical 7D actions')
    a, b = Rotation.from_rotvec(predicted[:, 3:6]), Rotation.from_rotvec(reference[:, 3:6])
    angles = np.degrees((a.inv()*b).magnitude())
    return [dict(horizon=i, executed=1 <= i < 9,
                 position_error_m=float(np.linalg.norm(predicted[i, :3]-reference[i, :3])),
                 rotation_error_deg=float(angles[i]),
                 gripper_sign_correct=bool((predicted[i, 6] >= 0) == (reference[i, 6] >= 0)),
                 gripper_abs_error=float(abs(predicted[i, 6]-reference[i, 6]))) for i in range(16)]


def matched_rollout(scene, initial, predict, *, max_steps=400, on_frame=None, on_step=None, on_plan=None):
    """No reset: preserve the caller's checked start. Observe every control step.

    First history is [frame0,frame0], then the latest two observations; horizon
    indices 1:9 match the original streaming dataset window convention.
    """
    if not 1 <= max_steps <= 400:
        raise ValueError('Use a 1–400 control-step budget')
    history = ObservationHistory(); history.append(initial)
    initial_height = float(scene.can_position()[2])
    rows, plans = [], []
    if on_frame: on_frame(initial, 0)
    while len(rows) < max_steps:
        prediction = np.asarray(predict(history.batch()))
        if prediction.shape != (16, 10) or not np.isfinite(prediction).all():
            raise ValueError('Expected a finite full (16,10) unnormalized prediction')
        plan = dict(plan=len(plans), at_control_step=len(rows), prediction=prediction.tolist(), execution_indices=[1, 9])
        plans.append(plan)
        if on_plan: on_plan(plan)
        for offset, action in enumerate(executed_chunk(prediction)):
            _, done = scene.step(action)
            observation = scene.observe(); history.append(observation)
            # Shared telemetry implementation is injected by the caller to avoid
            # a simulator dependency in the pure rollout contract.
            row = dict(step=len(rows)+1, plan=plan['plan'], plan_action_index=offset+1,
                       action=action.tolist(), success=scene.success(), done=bool(done),
                       can_rise_m=float(scene.can_position()[2]-initial_height))
            rows.append(row)
            if on_step: on_step(row, observation)
            if on_frame: on_frame(observation, row['step'])
            if row['success'] or done or len(rows) >= max_steps: break
        if rows[-1]['success'] or rows[-1]['done']: break
    return dict(status='completed', success=any(r['success'] for r in rows), control_steps=len(rows),
                plans=len(plans), maximum_can_rise_m=max([0.]+[r['can_rise_m'] for r in rows]),
                termination='success' if rows[-1]['success'] else 'environment_done' if rows[-1]['done'] else 'step_budget')


def comparison_summary(controls, policies, offline_rows, expected=3):
    control_ok = len(controls) == expected and all(
        r.get('status') == 'completed' and r.get('start', {}).get('matched') and r.get('success')
        for r in controls)
    paired = len(policies) == expected and all(
        r.get('status') == 'completed' and r.get('start', {}).get('matched') for r in policies)
    demo_names = {r['demo'] for r in controls}
    required = {(demo, index, mode, sampler, 0, horizon) for demo in demo_names
                for index in (0, 40, 80) for mode in ('stored', 'live_rgb', 'live_all')
                for sampler in (100, 20) for horizon in range(16)}
    available = {(r['demo'], r['frame'], r['input'], r['sampler_steps'], r['draw'], r['horizon']) for r in offline_rows}
    offline_complete = len(demo_names) == expected and required == available and len(offline_rows) == len(required)
    metrics = []
    groups = sorted(set((r['input'], r['sampler_steps']) for r in offline_rows))
    for mode, steps in groups:
        group = [r for r in offline_rows if r['input'] == mode and r['sampler_steps'] == steps and r['executed']]
        if group:
            metrics.append(dict(input=mode, sampler_steps=steps, action_rows=len(group),
                mean_position_error_cm=float(np.mean([r['position_error_m'] for r in group])*100),
                mean_rotation_error_deg=float(np.mean([r['rotation_error_deg'] for r in group])),
                gripper_sign_accuracy=float(np.mean([r['gripper_sign_correct'] for r in group]))))
    return dict(kind='frozen_can_matched_start_comparison',
        status='completed_diagnostic' if control_ok and paired and offline_complete else 'incomplete_or_unmatched_diagnostic',
        requested=expected, successful_reference_controls=sum(bool(r.get('success')) for r in controls),
        reference_controls_passed=control_ok, completed_policy_episodes=sum(r.get('status') == 'completed' for r in policies),
        policy_successes=sum(bool(r.get('success')) for r in policies), all_policy_starts_matched=paired,
        offline_complete=offline_complete, offline_action_rows=len(offline_rows),
        training_started=False, benchmark=False, offline_metrics=metrics,
        controls=controls, policies=policies,
        limits='Fit-start diagnosis only; image interventions show sensitivity, not a unique cause or a held-out success rate')


def write_comparison_report(output, summary, offline_rows):
    import matplotlib.pyplot as plt
    output = Path(output)
    write_json(output/'summary.json', summary)
    if offline_rows: write_csv(output/'offline-action-errors.csv', offline_rows)
    if summary['offline_metrics']: write_csv(output/'offline-summary.csv', summary['offline_metrics'])
    table = [dict(demo=r['demo'], status=r['status'], success=r.get('success', False),
                  start_matched=r.get('start', {}).get('matched', False), control_steps=r.get('control_steps'),
                  error=r.get('error')) for r in summary['policies']]
    if table: write_csv(output/'policy-episodes.csv', table)
    if offline_rows:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        labels = []
        for mode, steps in sorted(set((r['input'], r['sampler_steps']) for r in offline_rows)):
            group = [r for r in offline_rows if r['input'] == mode and r['sampler_steps'] == steps]
            label = f'{mode}/{steps}'; labels.append(label)
            for ax, key, scale in zip(axes, ('position_error_m', 'rotation_error_deg', 'gripper_sign_correct'), (100, 1, 100)):
                means = [np.mean([r[key] for r in group if r['horizon'] == i])*scale for i in range(16)]
                ax.plot(range(16), means, label=label)
        for ax, title in zip(axes, ('Position error (cm)', 'Rotation error (degrees)', 'Gripper sign accuracy (%)')):
            ax.set(title=title, xlabel='Prediction horizon index'); ax.axvspan(1, 8, color='gray', alpha=.1); ax.grid(alpha=.2)
        axes[0].legend(fontsize=7); fig.tight_layout()
        fig.savefig(output/'offline-comparison.png', dpi=150); fig.savefig(output/'offline-comparison.svg'); plt.close(fig)
    text = '# Frozen Can policy versus successful human controls\n\n'
    text += f"Status: **{summary['status']}**. Human controls: {summary['successful_reference_controls']}/{summary['requested']}; policy successes: {summary['policy_successes']}/{summary['completed_policy_episodes']} completed episodes.\n\n"
    text += 'These are matched fit starts, not a held-out benchmark. Failed or missing starts/episodes must not be hidden in a success percentage. No optimizer, EMA update or training runs here.\n\n'
    text += 'Stored inputs use HDF5 RGB directly. `live_rgb` changes only the two RGB histories and preserves stored low-dimensional inputs. `live_all` also changes low-dimensional inputs. Each intervention reuses the same random seed and sampler grid. Offline action rows use repeated endpoint padding and index 1:9 for executed actions.\n\n'
    text += 'A change between paired image conditions is evidence of model sensitivity to the visual domain; it does not uniquely prove a camera bug. Bad stored-input predictions suggest learning/action issues; accumulated rollout error can also reflect closed-loop distribution shift.\n\n'
    text += 'Use checkpoint provenance, physical errors, contact/finger/height traces and reference-versus-policy videos together. No automatic decision to retrain or accept a final policy is made.\n'
    (output/'report.md').write_text(text, encoding='utf-8')
    links = '\n'.join(f'<li><a href="{html.escape(p.relative_to(output).as_posix())}">{html.escape(p.relative_to(output).as_posix())}</a></li>'
                      for p in sorted(output.rglob('*')) if p.is_file() and p.suffix in ('.csv', '.mp4', '.png', '.json'))
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Frozen Can comparison</title><pre>'+html.escape(text)+'</pre><ul>'+links+'</ul>', encoding='utf-8')
