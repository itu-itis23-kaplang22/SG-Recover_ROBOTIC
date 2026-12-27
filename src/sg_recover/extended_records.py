"""Independent Can parameter ablations and fresh-seed larger-grid plans."""
from dataclasses import asdict
import re
import numpy as np

from .engine import Config
from .statistics import paired,holm,wilson
from .comparison_records import (atomic_json,completed_record,digest,snapshot_archive,
    make_protocol as base_protocol,CONDITIONS,METHODS,CONTRASTS)


def variant(method='sg_recover',**changes):
    return dict(method=method,config=asdict(Config(**changes)))


def make_protocol(*,mode='ablations',seeds_per_condition=3,max_hours=4.,workers=2,source_hashes=None,correction_only=False):
    protocol=base_protocol(seeds_per_condition=seeds_per_condition,max_hours=max_hours,workers=workers,source_hashes=source_hashes,correction_only=correction_only)
    if mode not in ('ablations','main'):raise ValueError('Choose ablations or main before inspecting outcomes')
    if mode=='ablations':
        variants={f'sg_k{k}':variant(candidates=k) for k in (1,4,8,16)}
        variants.update({name:variant('failure_aware',penalty=value) for name,value in
            [('fa_l0',0.),('fa_l05',.5),('fa_l1',1.),('fa_l2',2.)]})
        variants.update({f'age{age}':variant(checkpoint_age=age) for age in (8,32,64)})
        variants['early_abort']=variant('early_abort')
        comparisons=[('sg_k1','sg_k8'),('sg_k4','sg_k8'),('sg_k16','sg_k8'),
            ('fa_l0','fa_l1'),('fa_l05','fa_l1'),('fa_l2','fa_l1'),
            ('age8','sg_k8'),('age32','sg_k8'),('age64','sg_k8'),('early_abort','sg_k8')]
        first_seed=60000
    else:
        variants={method:variant(method) for method in METHODS};comparisons=list(CONTRASTS);first_seed=52000
    protocol.update(kind='can_extended_experiments_v2',mode=mode,variants=variants,methods=list(variants),
        seeds=list(range(first_seed,first_seed+seeds_per_condition)),contrasts=[list(pair) for pair in comparisons],
        ordering='seed then condition; all declared variants in deterministic rotation; a worker owns each complete block',
        primary_contrasts=[list(pair) for pair in CONTRASTS[:3]] if mode=='main' else [],
        secondary_contrast=list(CONTRASTS[3]) if mode=='main' else None,
        scope='can_parameter_ablations' if mode=='ablations' else 'can_fresh_seed_larger_grid',
        full_two_task_proposal_complete=False,
        rewind_depth_definition='minimum checkpoint task-phase age; actual rewind phase delta is logged, not a fixed geometric distance')
    return protocol


def jobs(protocol):
    result=[];methods=tuple(protocol['methods'])
    for seed in protocol['seeds']:
        for condition in protocol['conditions']:
            offset=len(result)%len(methods)
            result.append(dict(block=len(result),seed=seed,condition=condition,methods=list(methods[offset:]+methods[:offset])))
    return result


def episode_key(seed,condition,method):
    if condition not in CONDITIONS or not isinstance(seed,int) or seed<0 or not re.fullmatch('[a-z0-9_]+',method):
        raise ValueError('Invalid extended episode identity')
    return f'{seed}-{condition}-{method}'


def summarize(protocol,records):
    index={};groups=[];contrasts=[];pairing_errors=[]
    for row in records:
        key=row['condition'],row['method'],row['seed']
        if key in index:raise ValueError('Duplicate extended episode')
        if key[0] not in protocol['conditions'] or key[1] not in protocol['methods'] or key[2] not in protocol['seeds']:raise ValueError('Episode outside locked extended plan')
        if row['status']=='completed' and not isinstance(row.get('success'),bool):raise ValueError('Completed outcome must be binary')
        index[key]=row
    n=len(protocol['seeds'])
    for condition in protocol['conditions']:
        for seed in protocol['seeds']:
            values={index[(condition,m,seed)].get('initial_state_sha256') for m in protocol['methods']
                if index.get((condition,m,seed),{}).get('status')=='completed'}
            if None in values or len(values)>1:pairing_errors.append(dict(condition=condition,seed=seed,reason='Initial state mismatch'))
        for method in protocol['methods']:
            rows=[index[(condition,method,s)] for s in protocol['seeds'] if (condition,method,s) in index]
            valid=[r for r in rows if r['status']=='completed'];errors=sum(r['status']=='error' for r in rows)
            outcomes=[r['success'] for r in valid];wins=sum(outcomes);interval=wilson(outcomes) if outcomes else (None,None)
            latency=[value for r in valid for value in r.get('selection_seconds',[])]
            groups.append(dict(condition=condition,method=method,variant=protocol['variants'][method],planned=n,completed=len(valid),errors=errors,
                unattempted_or_interrupted=n-len(valid)-errors,successes=wins,success_rate=float(np.mean(outcomes)) if outcomes else None,
                wilson_low=interval[0],wilson_high=interval[1],planned_success_lower=wins/n,planned_success_upper=(wins+n-len(valid))/n,
                mean_steps=float(np.mean([r['steps'] for r in valid])) if valid else None,
                mean_rewinds=float(np.mean([r['rewinds'] for r in valid])) if valid else None,
                episodes_with_rewind=sum(r['rewinds']>0 for r in valid),
                episodes_with_external_intervention=sum(r.get('external_intervention_event_count',0)>0 for r in valid),
                memory_penalty_selections=sum(r.get('memory_penalty_selections',0) for r in valid),
                recovery_rank_selections=sum(r.get('recovery_rank_selections',0) for r in valid),
                selection_median_seconds=float(np.median(latency)) if latency else None,
                selection_p95_seconds=float(np.quantile(latency,.95)) if latency else None))
        for a,b in protocol['contrasts']:
            seeds=[s for s in protocol['seeds'] if all(index.get((condition,m,s),{}).get('status')=='completed' for m in (a,b))
                and not any(r['seed']==s and r['condition']==condition for r in pairing_errors)]
            family='parameter_ablations' if protocol['mode']=='ablations' else 'primary_perturbed' if condition!='nominal' and (a,b) in CONTRASTS[:3] else 'secondary_exploratory'
            row=dict(condition=condition,a=a,b=b,paired_n=len(seeds),planned_pairs=n,missing_or_error_pairs=n-len(seeds),seeds=seeds,family=family)
            if seeds:
                row.update(paired([index[(condition,a,s)]['success'] for s in seeds],[index[(condition,b,s)]['success'] for s in seeds]))
                row['mean_steps_a_minus_b']=float(np.mean([index[(condition,a,s)]['steps']-index[(condition,b,s)]['steps'] for s in seeds]))
                if a=='early_abort':row.update(paired_successes_lost=row['losses'],mean_steps_saved=-row['mean_steps_a_minus_b'])
            contrasts.append(row)
    for family in ('primary_perturbed','parameter_ablations'):
        members=[r for r in contrasts if r['family']==family]
        for row,p in zip(members,holm([r.get('mcnemar_exact_p',1.) for r in members])):
            row['holm_p']=p if row['paired_n'] else None;row['family_size']=len(members)
    return dict(groups=groups,contrasts=contrasts,pairing_errors=pairing_errors,
        completed=sum(r['status']=='completed' for r in records),errors=sum(r['status']=='error' for r in records),
        planned=n*len(protocol['conditions'])*len(protocol['methods']),
        inferential_limit='Actual completed N governs precision; errors and incomplete pairs remain visible. Can only; no claim of full proposal completion.')
