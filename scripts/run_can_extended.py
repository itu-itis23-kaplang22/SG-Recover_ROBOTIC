"""Independent fresh-seed Can parameter ablations or a larger seven-method grid."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0')
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('LP_NUM_THREADS','2')
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from sg_recover.extended_records import (atomic_json, completed_record, digest, episode_key,
    jobs, snapshot_archive, summarize)
from sg_recover.engine import Config, Method, run_episode
from sg_recover.disturbances import DisturbedCanScene, ProbeDisturbances


def collect(output, protocol):
    records=[];sha=digest(protocol)
    for job in jobs(protocol):
        for method in job['methods']:
            folder=output/'episodes'/episode_key(job['seed'],job['condition'],method)
            if (folder/'episode.json').is_file():
                row=json.loads((folder/'episode.json').read_text())
                if row['protocol_sha256']!=sha:raise ValueError('Mixed protocol records')
                records.append(row)
    return records


def write_tables(output, protocol, records):
    from sg_recover.training_records import write_csv
    analysis=summarize(protocol,records);atomic_json(output/'analysis.json',analysis)
    for name,rows in [('episodes',records),('method-summary',analysis['groups']),('ablation-comparisons',analysis['contrasts'])]:
        if rows:
            keys=sorted(set().union(*(r.keys() for r in rows)))
            write_csv(output/(name+'.csv'),[{k:json.dumps(r[k]) if isinstance(r.get(k),(list,dict)) else r.get(k) for k in keys} for r in rows])
    atomic_json(output/'progress.json',dict(completed=analysis['completed'],errors=analysis['errors'],
        planned=analysis['planned'],updated_unix=time.time()))
    return analysis


def figures(output, protocol, records):
    import matplotlib.pyplot as plt
    analysis=summarize(protocol,records);folder=output/'figures';folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=150);fig.savefig(folder/(name+'.svg'));plt.close(fig)
    methods,conditions=protocol['methods'],protocol['conditions']
    lookup={(r['condition'],r['method']):r for r in analysis['groups']}
    fig,axes=plt.subplots(1,2,figsize=(max(15,len(methods)*1.5),5))
    matrix=np.array([[lookup[c,m]['success_rate'] if lookup[c,m]['success_rate'] is not None else np.nan for m in methods] for c in conditions])
    image=axes[0].imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    fig.colorbar(image,ax=axes[0]);axes[0].set_title('Success among completed executions; missing cells blank')
    for ax in axes:
        ax.set_xticks(range(len(methods)),methods,rotation=35,ha='right');ax.set_yticks(range(len(conditions)),conditions)
    counts=np.array([[lookup[c,m]['completed'] for m in methods] for c in conditions])
    axes[1].imshow(counts,cmap='Blues',aspect='auto',vmin=0,vmax=len(protocol['seeds']))
    axes[1].set_title('Completed / planned; red suffix counts errors')
    for i,c in enumerate(conditions):
        for j,m in enumerate(methods):
            row=lookup[c,m];axes[1].text(j,i,f"{row['completed']}/{row['planned']} e{row['errors']}",ha='center',va='center',fontsize=8)
    save(fig,'success-and-completeness')
    fig,axes=plt.subplots(1,2,figsize=(max(14,len(methods)*1.5),5))
    valid=[r for r in analysis['contrasts'] if r['paired_n']]
    if valid:
        x=np.arange(len(valid));values=np.array([r['difference'] for r in valid]);ci=np.array([r['ci95'] for r in valid])
        axes[0].errorbar(x,values,yerr=np.maximum(0,np.array([values-ci[:,0],ci[:,1]-values])),fmt='o',capsize=3)
        axes[0].set_xticks(x,[f"{r['condition']}\n{r['a']} − {r['b']}\nn={r['paired_n']}" for r in valid],rotation=80,fontsize=6)
    axes[0].axhline(0,color='gray');axes[0].set_title('Paired success differences; bootstrap intervals (exploratory)')
    for j,m in enumerate(methods):
        values=[r['steps'] for r in records if r['method']==m and r['status']=='completed']
        if values:axes[1].boxplot(values,positions=[j],widths=.5)
    axes[1].set_xticks(range(len(methods)),methods,rotation=35,ha='right');axes[1].set_title('Physical steps, including rewind')
    save(fig,'paired-effects-and-steps')
    fig,axes=plt.subplots(1,2,figsize=(max(14,len(methods)*1.5),5))
    for ax,key,title in zip(axes,('episodes_with_rewind','memory_penalty_selections'),('Episodes exercising rewind','Actual failed-memory selection calls')):
        data=np.array([[lookup[c,m][key] for m in methods] for c in conditions])
        ax.imshow(data,cmap='Oranges',aspect='auto');ax.set_title(title)
        ax.set_xticks(range(len(methods)),methods,rotation=35,ha='right');ax.set_yticks(range(len(conditions)),conditions)
        for i in range(len(conditions)):
            for j in range(len(methods)):ax.text(j,i,str(data[i,j]),ha='center',va='center',fontsize=8)
    save(fig,'intervention-activation')
    fig,axes=plt.subplots(1,2,figsize=(max(14,len(methods)*1.5),5))
    for j,m in enumerate(methods):
        data=[x for r in records if r['status']=='completed' and r['method']==m for x in r.get('selection_seconds',[])]
        if data:axes[0].bar(j,np.median(data));axes[0].plot(j,np.quantile(data,.95),'kx')
    axes[0].set_xticks(range(len(methods)),methods,rotation=35,ha='right');axes[0].set_title('Sampling/selection wall latency: median bar, p95 cross (s)')
    reasons={}
    for r in records:
        reason=r.get('reason',r['status']);reasons[reason]=reasons.get(reason,0)+1
    axes[1].bar(list(reasons),list(reasons.values()));axes[1].tick_params(axis='x',rotation=35);axes[1].set_title('All observed termination states')
    save(fig,'latency-and-termination')


def episode_figures(folder, result):
    import matplotlib.pyplot as plt
    rows=[json.loads(line) for line in (folder/'physical-steps.jsonl').read_text().splitlines()]
    monitor=[e for e in result.events if e['kind']=='monitor']
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    if monitor:
        axes[0].plot([e['step'] for e in monitor],[e['score'] for e in monitor],label='score')
        axes[0].plot([e['step'] for e in monitor],[e['threshold'] for e in monitor],label='band threshold');axes[0].legend()
    if rows:
        axes[1].plot([r['step'] for r in rows],[r['can_position'][2] for r in rows],label='Can z')
        axes[1].plot([r['step'] for r in rows],[r['eef_position'][2] for r in rows],label='EEF z');axes[1].legend()
        axes[2].plot([r['step'] for r in rows],[r['action'][6] for r in rows],label='requested')
        axes[2].plot([r['step'] for r in rows],[r['applied_action'][6] for r in rows],label='applied');axes[2].legend()
    for event in result.events:
        if event['kind']=='rewind':
            for ax in axes:ax.axvline(event['step'],color='red',alpha=.4)
    for ax,title in zip(axes,('Learned alarm','Physical motion','Gripper commands')):
        ax.set_title(title);ax.set_xlabel('Cumulative physical step');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(folder/'episode-traces.png',dpi=120);fig.savefig(folder/'episode-traces.svg');plt.close(fig)


def worker(args, protocol):
    import h5py
    import torch
    from sg_recover.appearance_records import explicit_render_device
    from sg_recover.calibration import Band
    from sg_recover.fast_policy import build_policy
    from sg_recover.live_recovery import LiveRecoveryEnvironment
    from sg_recover.recovery_inputs import POLICY_SHA256,SCORES_SHA256,verify_calibration
    from sg_recover.scores import FrozenScoreModels
    from sg_recover.training_records import file_sha256
    from train_score_models import verify_policy
    from live_evaluator import seeded_scene
    from diagnose_can_replay import panel
    from PIL import Image
    import imageio.v2 as imageio
    sys.path.insert(0,str(args.source_root));torch.set_num_threads(1)
    sha=digest(protocol);device=torch.device('cuda:'+str(args.worker))
    assigned=[j for j in jobs(protocol) if j['block']%args.active_workers==args.worker]
    pending=[(j,m) for j in assigned for m in j['methods'] if completed_record(args.output/'episodes'/episode_key(j['seed'],j['condition'],m),sha) is None]
    if not pending:print('All assigned episodes already complete.',flush=True);return
    if not torch.cuda.is_available():raise RuntimeError('Enable a GPU accelerator')
    torch.cuda.set_device(device)
    print('Worker',args.worker,'loading actual models on',torch.cuda.get_device_name(device),flush=True)
    record=verify_policy(args.dataset,args.policy_dir,args.source_root,'can')
    if record['sha256']!=POLICY_SHA256 or file_sha256(args.scores/'score-models.pt')!=SCORES_SHA256:raise ValueError('Selected artifact hash mismatch')
    state=torch.load(args.policy_dir/'best.pt',map_location='cpu',weights_only=True)
    if state.get('kind')!='ema_policy_weights' or state['identity']!=record['identity']:raise ValueError('Selected weight metadata mismatch')
    policy=build_policy(args.source_root,'can',state['ema'],device);del state
    policy.eval().requires_grad_(False)
    models,identity=FrozenScoreModels.from_bundle(args.scores/'score-models.pt',policy,POLICY_SHA256)
    settings=dict(sampler_steps=20,sample_autocast=True,demonstration_look=True)
    if identity['policy_settings']!=settings:raise ValueError('Selected sampler/appearance mismatch')
    calibration=verify_calibration(args.calibration,POLICY_SHA256,SCORES_SHA256,settings,protocol['seeds'])
    band=Band.load(args.calibration/'band.npz')
    if len(band.mean)!=400 or not np.isfinite(band.quantile):raise ValueError('Finite 400-step band required')
    atomic_json(args.output/f'worker-{args.worker}-identity.json',dict(policy_sha256=POLICY_SHA256,
        scores_sha256=SCORES_SHA256,band_sha256=calibration['band_sha256'],policy_settings=settings,
        device=str(device),gpu=torch.cuda.get_device_name(device),torch=torch.__version__,
        config=asdict(Config()),render_device=0,protocol_sha256=sha))
    with h5py.File(args.dataset/'can/ph/image_abs.hdf5','r') as file:metadata=json.loads(file['data'].attrs['env_args'])
    if metadata['env_name']!='PickPlaceCan':raise ValueError('Expected Can source metadata')
    print('Worker',args.worker,'models, Dataset and real band verified; starting simulator episodes.',flush=True)
    import robosuite as suite
    disturbance=ProbeDisturbances(**{k:tuple(v) if isinstance(v,list) else v for k,v in protocol['disturbances'].items()})
    for job,method in pending:
        if time.time()>=args.deadline:print('Soft session deadline: no new episode.',flush=True);break
        key=episode_key(job['seed'],job['condition'],method);folder=args.output/'episodes'/key
        if folder.exists():
            previous=args.output/'previous-attempts';previous.mkdir(exist_ok=True)
            target=previous/(key+'-'+str(time.time_ns()));shutil.move(str(folder),str(target))
        folder.mkdir(parents=True)
        row=dict(seed=job['seed'],condition=job['condition'],method=method,status='started',protocol_sha256=sha,
            worker=args.worker,success=None,applied_command_overrides=0)
        row['variant_configuration']=protocol['variants'][method]
        atomic_json(folder/'in-progress.json',row)
        print('START',key,flush=True)
        adapter=writer=scene=None;started=time.perf_counter()
        try:
            writer=imageio.get_writer(str(folder/'rollout.mp4'),fps=20,codec='libx264',macro_block_size=1)
            def factory(seed, condition):
                nonlocal scene
                print('SIMULATOR',key,'constructing',flush=True)
                with explicit_render_device(suite,0):raw=seeded_scene(metadata,seed,400,True)
                scene=DisturbedCanScene(raw,condition,disturbance);scene.reset()
                sim=scene.environment.sim
                row['initial_state_sha256']=digest(dict(qpos=np.asarray(sim.data.qpos).tolist(),
                    qvel=np.asarray(sim.data.qvel).tolist(),camera_position=np.asarray(sim.model.cam_pos).tolist()))
                atomic_json(folder/'disturbance-specification.json',dict(scene.specification(),
                    status='locked_for_this_exploratory_comparison',protocol_sha256=sha))
                initial_frame=panel(scene.observe(),True)
                Image.fromarray(initial_frame).save(folder/'initial.png')
                writer.append_data(initial_frame)
                print('SIMULATOR',key,'reset and initial render complete',flush=True)
                return scene
            def transform(batch):return {k:torch.from_numpy(v).to(device) for k,v in batch.items()}
            def unnormalize(action):
                with torch.no_grad():return policy.normalizer['action'].unnormalize(torch.as_tensor(action,dtype=torch.float32,device=device)[None]).cpu().numpy()[0]
            with (folder/'physical-steps.jsonl').open('w') as log, (folder/'physical-steps.csv').open('w',newline='') as csvfile:
                csv_writer=None
                def physical(value):
                    nonlocal csv_writer
                    value.update(applied_action=scene.last_applied.tolist(),
                        gripper_joint_positions=np.asarray(adapter.last['robot0_gripper_qpos']).tolist(),
                        eef_body_quaternion=np.asarray(adapter.last['robot0_eef_quat']).tolist(),
                        eef_site_quaternion=np.asarray(adapter.last['robot0_eef_quat_site']).tolist(),
                        contacts=int(scene.environment.sim.data.ncon),
                        camera_world_position=np.asarray(scene.environment.sim.data.cam_xpos[
                            scene.environment.sim.model.camera_name2id('agentview')]).tolist())
                    row['applied_command_overrides']+=int(not np.array_equal(value['action'],scene.last_applied))
                    log.write(json.dumps(value,allow_nan=False)+'\n');log.flush()
                    if csv_writer is None:
                        csv_writer=csv.DictWriter(csvfile,fieldnames=list(value));csv_writer.writeheader()
                    csv_writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in value.items()});csvfile.flush()
                    writer.append_data(panel(adapter.last,True))
                    if value['step']==1 or value['step']%40==0:
                        elapsed=time.perf_counter()-started
                        progress=dict(key=key,step=value['step'],kind=value['kind'],elapsed_seconds=elapsed)
                        atomic_json(args.output/f'worker-{args.worker}-heartbeat.json',progress)
                        print('PROGRESS',key,value['step'],'/400',value['kind'],round(elapsed,1),'s',flush=True)
                    if time.perf_counter()-started>protocol['episode_timeout_seconds']:
                        raise TimeoutError('Episode wall timeout; censored/error, not robot task failure')
                adapter=LiveRecoveryEnvironment(factory,unnormalize,bounds=[[-1,-1,.6],[1,1,1.7]],
                    budget=400,transform=transform,on_step=physical)
                result=run_episode(adapter,models,band,Method(protocol['variants'][method]['method']),job['seed'],job['condition'],Config(**protocol['variants'][method]['config']))
            atomic_json(folder/'engine-result.json',asdict(result))
            Image.fromarray(panel(adapter.last,True)).save(folder/'final.png')
            actions=[e for e in result.events if e['kind']=='action']
            row.update(status='completed',success=result.success,steps=result.steps,rewinds=result.rewinds,
                rewind_steps=result.rewind_steps,alarms=result.alarms,reason=result.reason,
                wall_seconds=result.wall_seconds,selection_seconds=result.selection_seconds,
                recovery_rank_selections=sum(e['recovery'] and e['candidates']>1 for e in actions),
                memory_penalty_selections=sum(e.get('selection_mode')=='failure_aware' and e.get('failed_counterparts',0)>0 and protocol['variants'][method]['config']['penalty']>0 for e in actions))
            try:episode_figures(folder,result)
            except Exception as error:atomic_json(folder/'plot-error.json',dict(error=str(error)))
        except Exception as error:
            row.update(status='error',error=str(error),traceback=traceback.format_exc(),wall_seconds=time.perf_counter()-started)
            print('ERROR',key,str(error),flush=True)
        finally:
            if scene is not None:
                atomic_json(folder/'disturbance-events.json',scene.events)
                row['external_intervention_event_count']=len(scene.events)
            for resource in (writer,adapter):
                if resource is not None:
                    try:resource.close()
                    except Exception as error:row.update(status='error',error='Close failed: '+str(error))
            row['evidence_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
                if p.is_file() and p.name not in ('episode.json','in-progress.json')}
            atomic_json(folder/'episode.json',row)
        print('END',key,row['status'],'success',row['success'],'seconds',round(row.get('wall_seconds',0),1),flush=True)


def coordinator(args, protocol):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('GPU is required for the real comparison')
    workers=min(protocol['workers'],torch.cuda.device_count());args.output.mkdir(parents=True,exist_ok=True)
    deadline=time.time()+protocol['max_hours']*3600
    atomic_json(args.output/'invocation.json',dict(started_unix=time.time(),deadline_unix=deadline,
        active_gpu_workers=workers,requested_gpu_workers=protocol['workers'],protocol_sha256=digest(protocol)))
    atomic_json(args.output/'planned-episodes.json',[dict(seed=j['seed'],condition=j['condition'],method=m,
        block=j['block'],gpu_worker=j['block']%workers) for j in jobs(protocol) for m in j['methods']])
    print('LOCKED PLAN:',len(jobs(protocol))*len(protocol['methods']),'episodes;',workers,'GPU workers;',protocol['max_hours'],'hour soft limit',flush=True)
    processes=[];files=[];offsets=[0]*workers;last_signature=None;last_archive=0.
    archive=args.output.parent/'partial-extended-report.zip'
    try:
        for i in range(workers):
            path=args.output/f'worker-{i}.log';file=path.open('w');files.append(file)
            command=[sys.executable,'-u',__file__]
            for name in ('dataset','policy-dir','scores','calibration','source-root','output','protocol'):
                command.extend(['--'+name,str(getattr(args,name.replace('-','_')))])
            command.extend(['--worker',str(i),'--active-workers',str(workers),'--deadline',str(deadline)])
            processes.append(subprocess.Popen(command,stdout=file,stderr=subprocess.STDOUT,env=os.environ.copy()))
        while True:
            for i in range(workers):
                with (args.output/f'worker-{i}.log').open() as log:
                    log.seek(offsets[i]);new=log.read();offsets[i]=log.tell()
                if new:print(f'[GPU worker {i}] '+new,end='',flush=True)
            records=collect(args.output,protocol)
            signature=digest(records)
            if signature!=last_signature:
                analysis=write_tables(args.output,protocol,records);last_signature=signature
                print('SAVED',analysis['completed'],'completed,',analysis['errors'],'errors /',analysis['planned'],flush=True)
            if time.time()-last_archive>=180:
                snapshot_archive(args.output.parent,archive);last_archive=time.time()
            if all(p.poll() is not None for p in processes):break
            if time.time()>deadline+protocol['episode_timeout_seconds']+60:
                print('Hard deadline grace exceeded; preserving partial results and stopping workers.',flush=True)
                break
            time.sleep(2)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for file in files:file.close()
        records=collect(args.output,protocol);analysis=write_tables(args.output,protocol,records)
        try:figures(args.output,protocol,records)
        except Exception as error:atomic_json(args.output/'plot-error.json',dict(error=str(error),traceback=traceback.format_exc()))
        codes=[p.returncode for p in processes]
        complete=analysis['completed']==analysis['planned'] and not analysis['errors']
        atomic_json(args.output/'summary.json',dict(status='completed_declared_can_grid' if complete else 'partial_or_error_declared_can_grid',
            completed=analysis['completed'],errors=analysis['errors'],planned=analysis['planned'],worker_returncodes=codes,
            full_proposal_benchmark=False,training_started=False,protocol_sha256=digest(protocol),
            limits=analysis['inferential_limit']))
        (args.output/'report.md').write_text(
            '# Can comparison and component ablations\n\n'
            +f"Completed {analysis['completed']} / {analysis['planned']} planned episodes; {analysis['errors']} errors.\n\n"
            +'This is a declared Can-only grid, not the full proposal benchmark. Tables retain missing/error denominators, '
            +'initial-state pairing checks, actual intervention activation and all predeclared contrasts. '
            +'The early-abort comparison uses SG-Recover as its reference, not failure-aware. '
            +'No trained policy, score or calibration was refitted.\n\n'
            +'All completed episodes retain videos, physical JSONL, events, candidate scores, selected normalized chunks and artifact/source identities. '
            +'Failures and earlier attempts remain archived. Sample sizes can be too small for useful inferential precision; '
            +'complete-case paired estimates may be biased by missing/error runs. Calibration coverage is not claimed after interventions.\n',encoding='utf-8')
        snapshot_archive(args.output.parent,archive)
        print('FINAL',analysis['completed'],'completed /',analysis['planned'],'planned;',analysis['errors'],'errors. Archive:',archive,flush=True)
    if any(c!=0 for c in codes):raise RuntimeError('One or more GPU workers failed; retained logs and partial report')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','policy-dir','scores','calibration','source-root','output','protocol'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--worker',type=int,default=-1);p.add_argument('--active-workers',type=int,default=1)
    p.add_argument('--deadline',type=float,default=float('inf'));args=p.parse_args()
    protocol=json.loads(args.protocol.read_text())
    from sg_recover.extended_records import make_protocol
    expected=make_protocol(seeds_per_condition=len(protocol['seeds']),max_hours=protocol['max_hours'],
        workers=protocol['workers'],source_hashes=protocol['source_hashes'],correction_only=protocol['correction_only'],mode=protocol['mode'])
    if protocol!=expected:raise ValueError('Unsupported or altered protocol; rebuild before observing outcomes')
    if args.worker>=0:
        try:worker(args,protocol)
        except Exception as error:
            atomic_json(args.output/f'worker-{args.worker}-error.json',dict(error=str(error),traceback=traceback.format_exc()));raise
    else:coordinator(args,protocol)


if __name__=='__main__':main()
