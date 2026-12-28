"""Framework-free extension schedule, paired records and durable small-report export."""
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from sg_recover.training_records import file_sha256, learning_rate, write_csv, write_json


def extension_config(parent, stage, parent_step):
    if parent_step < 1 or stage['additional_steps'] < 2:
        raise ValueError('Parent and additional step counts must be positive')
    if not 0 <= stage['warmup_steps'] < stage['additional_steps']:
        raise ValueError('Warmup must be shorter than the new stage')
    if stage['learning_rate'] <= 0 or stage['training_wall_seconds'] <= 0:
        raise ValueError('Positive learning rate and wall budget required')
    result = dict(parent)
    result.update(tasks=['can'], max_steps=parent_step+stage['additional_steps'],
        learning_rate=stage['learning_rate'], warmup_steps=stage['warmup_steps'],
        validate_every=stage['validate_every'], checkpoint_every=stage['checkpoint_every'],
        validation_samples=stage['flow_validation_windows'], wall_time_seconds=stage['training_wall_seconds'])
    return result


def stage_learning_rate(global_step, parent_step, additional_steps, warmup, base):
    return learning_rate(global_step-parent_step, additional_steps, warmup, base)


def select_comparison_panel(fit, validation):
    from sg_recover.policy_diagnostics import select_windows
    panel = []; seen = set()
    for view, count, cohort in ((validation,4,'historic'), (fit,2,'historic'), (validation,8,'additional')):
        for selected in select_windows(view,count):
            key=(view.partition,selected['window_index'])
            if key not in seen:
                panel.append(dict(selected,cohort=cohort)); seen.add(key)
    return panel


def read_csv(path):
    if not Path(path).exists(): return []
    with Path(path).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def paired_action_rows(before, after):
    keys=('partition','cohort','window_index','demo','start','prediction_seed','offset')
    def indexed(rows):
        result={}
        for row in rows:
            key=tuple(str(row[k]) for k in keys)
            if key in result: raise ValueError('Duplicate paired action key')
            result[key]=row
        return result
    left,right=indexed(before),indexed(after)
    if set(left)!=set(right): raise ValueError('Before/after action panels differ')
    paired=[]
    for key in sorted(left):
        a,b=left[key],right[key]
        row={k:a[k] for k in keys};row['executed']=str(a['executed']).lower()=='true'
        for field in ('position_error_m','rotation_error_deg','gripper_absolute_error','normalized_mse'):
            row[field+'_before']=float(a[field]);row[field+'_after']=float(b[field])
            row[field+'_change']=float(b[field])-float(a[field])
        paired.append(row)
    return paired


def create_small_archive(run_root, archive):
    """Hash all small records; reference checkpoint digests rather than ZIP weight bytes."""
    run_root,archive=Path(run_root),Path(archive)
    small=[];weights=[]
    for path in sorted(run_root.rglob('*')):
        if not path.is_file() or path.name=='output-inventory.json':continue
        if any(p in ('.cache','__pycache__') for p in path.parts):continue
        rel=path.relative_to(run_root).as_posix()
        if path.suffix in ('.pt','.partial'):
            weights.append(dict(path=rel,bytes=path.stat().st_size,in_small_zip=False));continue
        small.append(dict(path=rel,bytes=path.stat().st_size,sha256=file_sha256(path)))
    write_json(run_root/'output-inventory.json',dict(small_files=small,weight_files=weights,
        weight_digest_source='artifacts/can/checkpoints.json; preserve full saved output',
        original_training_weights_copied=False))
    with ZipFile(archive,'w',ZIP_DEFLATED) as zipped:
        for row in small:
            zipped.write(run_root/row['path'],Path(run_root.name)/row['path'])
        zipped.write(run_root/'output-inventory.json',Path(run_root.name)/'output-inventory.json')
    return dict(path=str(archive),bytes=archive.stat().st_size,sha256=file_sha256(archive))


def render_extension_report(run_root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run_root=Path(run_root);figures=run_root/'comparison-figures';figures.mkdir(exist_ok=True)
    phases=[]
    for phase in ('before','after'):
        for row in read_csv(run_root/'offline'/phase/'metrics.csv'):
            if row['method']=='policy' and row['offsets']=='executed':phases.append(dict(phase=phase,**row))
    write_csv(run_root/'offline-comparison.csv',phases)
    left=read_csv(run_root/'offline/before/action-errors.csv');right=read_csv(run_root/'offline/after/action-errors.csv')
    if left and right:
        paired=paired_action_rows(left,right);write_csv(run_root/'paired-action-changes.csv',paired)
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,field,title in zip(axes,('position_error_m','rotation_error_deg','gripper_absolute_error'),
                                ('Position error (m)','Rotation error (degrees)','Gripper absolute error')):
            for partition,color in (('fit','tab:blue'),('validation','tab:orange')):
                chosen=[r for r in paired if r['executed'] and r['partition']==partition]
                if chosen:
                    ax.plot([0,1],[np.mean([r[field+'_before'] for r in chosen]),np.mean([r[field+'_after'] for r in chosen])],
                            marker='o',label=partition,color=color)
            ax.set(title=title,xticks=[0,1],xticklabels=['original','selected extension']);ax.grid(alpha=.2);ax.legend()
        fig.suptitle('Same recorded windows and noise seeds; lower is better')
        fig.tight_layout();fig.savefig(figures/'paired-offline-errors.png',dpi=150);fig.savefig(figures/'paired-offline-errors.svg');plt.close(fig)
    live=[]
    for phase in ('before','after'):
        for row in read_csv(run_root/'live'/phase/'episodes.csv'):live.append(dict(phase=phase,**row))
    write_csv(run_root/'live-comparison.csv',live)
    paired_live=[]
    for seed in sorted({r['seed'] for r in live}):
        a=next((r for r in live if r['phase']=='before' and r['seed']==seed),None)
        b=next((r for r in live if r['phase']=='after' and r['seed']==seed),None)
        if a and b:paired_live.append(dict(seed=seed,before_status=a['status'],after_status=b['status'],
            before_success=a['success'],after_success=b['success'],before_steps=a.get('control_steps'),after_steps=b.get('control_steps')))
    write_csv(run_root/'paired-live-outcomes.csv',paired_live)
    history=read_csv(run_root/'artifacts/can/training.csv')
    validation=read_csv(run_root/'artifacts/can/validation.csv')
    if history:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        axes[0].plot([int(r['step']) for r in history],[float(r['loss']) for r in history],alpha=.6)
        axes[0].set(title='Original and continued optimization',xlabel='Global optimizer update',ylabel='Training flow MSE')
        if validation:
            axes[1].plot([int(r['step']) for r in validation],[float(r['ema_flow_mse']) for r in validation],marker='o')
        axes[1].set(title='Extension-only fixed validation panel',xlabel='Global optimizer update',ylabel='EMA flow MSE')
        for ax in axes:ax.axvline(1000,ls='--',color='grey');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figures/'learning-curves.png',dpi=150);fig.savefig(figures/'learning-curves.svg');plt.close(fig)
    status=json.loads((run_root/'pipeline-status.json').read_text(encoding='utf-8')) if (run_root/'pipeline-status.json').exists() else {}
    lines=['# Can extension: complete experiment record','',
        'Pipeline status: '+str(status.get('status','unknown')),'',
        'Original checkpoints stay in their saved input. This output preserves new last/best weights, source, configs, logs, diagnostics and live records.',
        'The small ZIP excludes weight bytes. Preserve the full saved output directory to retain resumable training.',
        'Selection uses the declared fixed flow-validation panel, not the live success outcomes. Selected best may be the unchanged stage-start EMA if training does not improve it.',
        'Offline error and command-sign agreement are not task success. Three live seeds per policy are a small descriptive comparison.',
        'Every phase status must be checked: a partial/failed phase is not a completed experiment.','',
        '## Executed-offset offline results','','| Phase | Partition | Position (m) | Rotation (degrees) | Grip sign agreement |','| --- | --- | --- | --- | --- |']
    for r in phases:lines.append(f"| {r['phase']} | {r['partition']} | {r['position_error_m']} | {r['rotation_error_deg']} | {r['gripper_sign_accuracy']} |")
    lines+=['','## Matched live trials','','| Seed | Before status | Before success | After status | After success |','| --- | --- | --- | --- | --- |']
    for r in paired_live:lines.append(f"| {r['seed']} | {r['before_status']} | {r['before_success']} | {r['after_status']} | {r['after_success']} |")
    lines+=['','## Evidence','','- `artifacts/can/last.pt`: actual resumable policy/EMA/Adam/scaler/RNG state.',
        '- `artifacts/can/best.pt`: selected EMA evaluation weights; see checkpoint hashes and global step.',
        '- `artifacts/can/stage-transition.json`, `resume-test.json`, `config.json`: parent identity, stage schedule and exact serialization gate.',
        '- `offline/`: full before/after predictions, per-offset errors, aggregate/cohort metrics, camera/action plots.',
        '- `live/`: paired seeded episodes, per-step actions/states, complete plans, images and sample videos.',
        '- `runtime-code/`, `upstream-source/`, `process-logs/`: executed implementation, original license and phase logs.',
        '- `pipeline-status.json`, `output-inventory.json`: explicit phase outcomes and hashes.','',
        'Scene equivalence remains unproven. Improvement from this stage does not establish recovery benefit or calibration coverage.','']
    for p in sorted(figures.glob('*.png')):lines.append(f'![{p.stem}](comparison-figures/{p.name})')
    (run_root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    parts=['<!doctype html><meta charset="utf-8"><title>Can extension experiment</title>',
        '<style>body{font:16px system-ui;max-width:1200px;margin:32px auto}pre{white-space:pre-wrap}img{max-width:100%}</style>',
        '<pre>'+html.escape('\n'.join(r for r in lines if not r.startswith('![')))+'</pre>']
    for p in sorted(figures.glob('*.png')):parts.append('<h2>'+html.escape(p.stem)+'</h2><img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">')
    (run_root/'report.html').write_text('\n'.join(parts),encoding='utf-8')
