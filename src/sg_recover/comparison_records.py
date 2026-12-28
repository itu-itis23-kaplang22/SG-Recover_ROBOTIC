"""Locked exploratory comparison plans, resumable records and honest paired analysis."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from .statistics import wilson, paired, holm

METHODS = ('policy', 'detect_stop', 'blind_retry', 'random_k', 'sg_recover', 'failure_aware', 'early_abort')
CONDITIONS = ('object_displacement', 'gripper_open', 'nominal', 'camera_shift', 'initial_pose_shift')
CONTRASTS = (('sg_recover', 'blind_retry'), ('sg_recover', 'random_k'),
             ('failure_aware', 'sg_recover'), ('early_abort', 'sg_recover'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def make_protocol(*, seeds_per_condition=5, max_hours=4., workers=2, source_hashes=None, correction_only=False):
    if not isinstance(seeds_per_condition, int) or not 1 <= seeds_per_condition <= 100:
        raise ValueError('Choose 1 to 100 paired starts before observing outcomes')
    if workers not in (1, 2) or not np.isfinite(max_hours) or not .1 <= max_hours <= 12:
        raise ValueError('Use one/two GPU workers and an explicit 0.1 to 12 hour soft limit')
    return dict(kind='can_comparison_ablation_v2', protocol_revision='physical-timing-v2',
        correction_only=bool(correction_only), supersedes_conditions=['object_displacement','gripper_open'],
        correction_reason='Replay-informed manipulation validity correction, not performance-based model selection', scope='can_only_exploratory_not_full_proposal',
        methods=list(METHODS), conditions=list(CONDITIONS[:2] if correction_only else CONDITIONS), seeds=list(range(50000, 50000+seeds_per_condition)),
        max_hours=float(max_hours), workers=workers, episode_timeout_seconds=1200,
        ordering='seed then condition; all seven methods in a rotated order per block; workers own entire blocks',
        stop_rule='soft wall deadline checked between episodes; no outcome-based stopping; incomplete pairs explicit',
        video='all physical steps, 20 fps, two camera panel; no frame skipping',
        disturbances=dict(onset=48, object_onset=24, gripper_duration=8, object_translation=[0., .04, 0.],
            initial_translation=[.04, 0., 0.], camera_up=.10,
            object_xy_low=[-.4, -.7], object_xy_high=[.5, .4]),
        initial_shift_outside_training_distribution_verified=False,
        placement_collision_free_certified=False,
        primary_contrasts=[list(x) for x in CONTRASTS[:3]],
        secondary_contrast=list(CONTRASTS[3]),
        source_hashes=source_hashes or {})


def jobs(protocol):
    result=[]
    for seed in protocol['seeds']:
        for condition in protocol['conditions']:
            offset=len(result)%len(METHODS)
            result.append(dict(block=len(result), seed=seed, condition=condition,
                               methods=list(METHODS[offset:]+METHODS[:offset])))
    return result


def episode_key(seed, condition, method):
    if condition not in CONDITIONS or method not in METHODS or not isinstance(seed, int) or seed < 0:
        raise ValueError('Invalid episode identity')
    return f'{seed}-{condition}-{method}'


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def completed_record(folder, protocol_sha):
    """Only immutable, checksum-verified successful execution can be reused.

    ``success=False`` with status completed is a valid completed robot failure.
    Errors/timeouts are retained as attempts and retried on a later invocation.
    """
    folder=Path(folder)
    if not (folder/'episode.json').is_file():return None
    row=json.loads((folder/'episode.json').read_text(encoding='utf-8'))
    if row.get('protocol_sha256')!=protocol_sha:raise ValueError('Resume protocol/source identity mismatch')
    if row.get('status')!='completed':return None
    required={'engine-result.json', 'physical-steps.jsonl', 'rollout.mp4'}
    hashes=row.get('evidence_sha256', {})
    if not required <= set(hashes):raise ValueError('Completed episode lacks evidence hashes')
    for name, expected in hashes.items():
        path=folder/name
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe evidence path')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Resume evidence mismatch: '+name)
    return row


def summarize(protocol, records):
    """Errors and missing runs remain explicit; never replace them with robot failures."""
    index={}
    for row in records:
        key=(row['condition'], row['method'], row['seed'])
        if key in index:raise ValueError('Duplicate episode identity in analysis')
        if key[0] not in protocol['conditions'] or key[1] not in protocol['methods'] or key[2] not in protocol['seeds']:
            raise ValueError('Record outside locked plan')
        if row['status']=='completed' and not isinstance(row.get('success'), (bool, np.bool_)):
            raise ValueError('Completed outcome must be binary')
        index[key]=row
    groups=[]; contrasts=[];pairing_errors=[]
    for condition in protocol['conditions']:
        for seed in protocol['seeds']:
            present=[index[(condition,m,seed)] for m in protocol['methods'] if (condition,m,seed) in index and index[(condition,m,seed)]['status']=='completed']
            identities={r.get('initial_state_sha256') for r in present}
            if None in identities or len(identities)>1:
                pairing_errors.append(dict(condition=condition,seed=seed,reason='Missing or unequal initial physical-state identity'))
    planned=len(protocol['seeds'])
    for condition in protocol['conditions']:
        for method in protocol['methods']:
            rows=[index[(condition,method,s)] for s in protocol['seeds'] if (condition,method,s) in index]
            valid=[r for r in rows if r['status']=='completed'];wins=sum(r['success'] for r in valid)
            errors=sum(r['status']=='error' for r in rows)
            outcome=[r['success'] for r in valid]; interval=wilson(outcome) if outcome else (None,None)
            latency=[v for r in valid for v in r.get('selection_seconds', [])]
            groups.append(dict(condition=condition, method=method, planned=planned, completed=len(valid),
                errors=errors, unattempted_or_interrupted=planned-len(valid)-errors,
                successes=wins, success_rate=float(np.mean(outcome)) if outcome else None,
                wilson_low=interval[0], wilson_high=interval[1],
                planned_success_lower=wins/planned, planned_success_upper=(wins+planned-len(valid))/planned,
                mean_steps=float(np.mean([r['steps'] for r in valid])) if valid else None,
                mean_rewinds=float(np.mean([r['rewinds'] for r in valid])) if valid else None,
                mean_alarms=float(np.mean([r.get('alarms',0) for r in valid])) if valid else None,
                early_abort_terminations=sum(r.get('reason')=='early_abort' for r in valid),
                episodes_with_rewind=sum(r['rewinds']>0 for r in valid),
                episodes_with_external_intervention=sum(r.get('external_intervention_event_count',0)>0 for r in valid),
                applied_command_overrides=sum(r.get('applied_command_overrides',0) for r in valid),
                recovery_rank_selections=sum(r.get('recovery_rank_selections',0) for r in valid),
                memory_penalty_selections=sum(r.get('memory_penalty_selections',0) for r in valid),
                selection_median_seconds=float(np.median(latency)) if latency else None,
                selection_p95_seconds=float(np.quantile(latency,.95)) if latency else None))
        for a,b in CONTRASTS:
            seeds=[s for s in protocol['seeds'] if all(index.get((condition,m,s),{}).get('status')=='completed' for m in (a,b))
                and not any(r['condition']==condition and r['seed']==s for r in pairing_errors)]
            row=dict(condition=condition, a=a, b=b, paired_n=len(seeds), planned_pairs=planned,
                missing_or_error_pairs=planned-len(seeds), seeds=seeds,
                family='primary_perturbed' if condition!='nominal' and (a,b) in CONTRASTS[:3] else 'secondary_exploratory')
            if seeds:
                row.update(paired([index[(condition,a,s)]['success'] for s in seeds],
                                  [index[(condition,b,s)]['success'] for s in seeds], bootstrap=10000))
                row['mean_steps_a_minus_b']=float(np.mean([index[(condition,a,s)]['steps']-index[(condition,b,s)]['steps'] for s in seeds]))
                if a=='early_abort':
                    row.update(paired_successes_lost=row['losses'],paired_successes_gained=row['wins'],
                        mean_steps_saved=-row['mean_steps_a_minus_b'])
            contrasts.append(row)
    # The entire 12-test primary family remains fixed even when some cells are missing.
    primary=[r for r in contrasts if r['family']=='primary_perturbed']
    adjusted=holm([r.get('mcnemar_exact_p',1.) for r in primary])
    for row,p in zip(primary,adjusted):
        row['holm_p']=p if row['paired_n'] else None
        row['family_size']=len(primary)
    return dict(groups=groups, contrasts=contrasts, pairing_errors=pairing_errors,completed=sum(r['status']=='completed' for r in records),
        errors=sum(r['status']=='error' for r in records), planned=planned*len(protocol['conditions'])*len(protocol['methods']),
        inferential_limit='Exploratory small sample; complete-pair estimates may be biased by missing/error runs. No post-intervention CP guarantee.')


def snapshot_archive(run_root, destination):
    """Snapshot available evidence, excluding active videos, weights, caches and archives."""
    run_root,destination=Path(run_root),Path(destination)
    temporary=destination.with_name(destination.name+'.partial');inventory=[]
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=1) as archive:
        for path in sorted(run_root.rglob('*')):
            if not path.is_file() or any(x in ('__pycache__','.cache') for x in path.parts):continue
            if path.name=='archive-inventory.json':continue
            if path.suffix in ('.pt','.zip','.partial','.pyc'):continue
            if path.suffix=='.mp4' and not (path.parent/'episode.json').is_file():continue
            data=path.read_bytes();relative=path.relative_to(run_root).as_posix()
            archive.writestr(relative,data)
            inventory.append(dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        archive.writestr('archive-inventory.json',json.dumps(inventory,indent=2)+'\n')
    temporary.replace(destination)
    return len(inventory)
