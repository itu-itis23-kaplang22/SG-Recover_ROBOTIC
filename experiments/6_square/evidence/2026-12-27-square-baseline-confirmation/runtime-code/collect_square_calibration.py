"""Square-only success-ordered real calibration; never accepts a Can policy or band."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0')
os.environ.setdefault('LP_NUM_THREADS','1')
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from collect_calibration import claim,finished_prefix,enough,abandon,used_records,calibrate,plot
from sg_recover.training_records import file_sha256,write_json,write_csv
from sg_recover.comparison_records import atomic_json


def episode(policy,models,metadata,seed,config,output):
    import imageio.v2 as imageio
    import torch
    from square_evaluator import seeded_square
    from evaluate_policy_pilot import frame_panel
    from sg_recover.live_rollout import run_can_episode
    row=dict(seed=seed,status='error',success=False,scores=[],rnd=[]);scene=writer=None
    try:
        scene=seeded_square(metadata,seed,400,True)
        writer=imageio.get_writer(str(output/'videos'/f'seed-{seed}.mp4'),fps=5,codec='libx264',macro_block_size=1)
        rng=np.random.default_rng(np.random.SeedSequence([seed,0,1]))
        def predict(obs):
            values={k:torch.from_numpy(v).to(policy.device) for k,v in obs.items()}
            row['scores'].append(models.detect(values));chunks=models.sample(values,1,rng)
            row['rnd'].append(float(models.score(values,chunks)[0]))
            with torch.no_grad():return policy.normalizer['action'].unnormalize(torch.from_numpy(chunks).to(policy.device)).float().cpu().numpy()[0]
        result,steps=run_can_episode(scene,predict,max_steps=400,
            on_frame=lambda obs,step:writer.append_data(frame_panel(obs)))
        if not np.isfinite(row['scores']+row['rnd']).all():raise ValueError('Nonfinite Square score')
        if 'maximum_can_rise_m' in result:result['maximum_square_rise_m']=result.pop('maximum_can_rise_m')
        row.update(result,status='completed');write_csv(output/'episodes'/f'seed-{seed}-steps.csv',
            [{k.replace('can_','square_'):v for k,v in step.items()} for step in steps])
    except Exception as error:row.update(error=str(error),traceback=traceback.format_exc())
    finally:
        if writer is not None:writer.close()
        if scene is not None:scene.environment.close()
    return row


def worker(args,config):
    import h5py,torch
    from sg_recover.fast_policy import build_policy
    from sg_recover.scores import FrozenScoreModels
    torch.set_num_threads(1);device=torch.device(args.device);torch.cuda.set_device(device)
    with h5py.File(args.dataset/'square/ph/image_abs.hdf5','r') as file:metadata=json.loads(file['data'].attrs['env_args'])
    policy=build_policy(args.source_root,'square',torch.load(args.policy_dir/'best.pt',map_location='cpu',weights_only=True)['ema'],device)
    policy.eval().requires_grad_(False)
    identity=json.loads((args.output/'identity.json').read_text())
    models,score_identity=FrozenScoreModels.from_bundle(args.scores/'score-models.pt',policy,identity['policy_checkpoint_sha256'])
    if score_identity['task']!='square':raise ValueError('Can scores cannot calibrate Square')
    while (seed:=claim(args.output,config,args.worker)) is not None:
        record=dict(episode(policy,models,metadata,seed,config,args.output),worker=args.worker)
        atomic_json(args.output/'episodes'/f'seed-{seed}.json',record)
        print(seed,record['status'],record['success'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','policy-dir','scores','source-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--config',type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--worker',type=int)
    args=p.parse_args();sys.path.insert(0,str(args.source_root))
    if args.worker is not None:return worker(args,json.loads((args.output/'config.json').read_text()))
    import torch
    from train_score_models import verify_policy
    from sg_recover.scores import load_bundle
    config=dict(first_seed=45000,successes=200,maximum_attempts=500,hours=2.,workers_per_gpu=1,
        max_steps=400,execute=8,alpha=.05,minimum_active=20,example_videos=500)
    allowed=set(config)
    if args.config:config.update(json.loads(args.config.read_text()))
    if (set(config)!=allowed or config['successes']!=200 or config['alpha']!=.05 or config['max_steps']!=400
            or config['execute']!=8 or config['minimum_active']!=20 or config['workers_per_gpu']!=1
            or config['first_seed']<45000 or config['maximum_attempts']<200 or config['hours']<=0):
        raise ValueError('Square calibration requires declared 100+100 success, horizon, seed and active-run rules')
    if not torch.cuda.is_available():raise RuntimeError('A GPU is required for real Square calibration')
    args.output.mkdir(parents=True,exist_ok=False)
    for name in ('claims','episodes','videos'):(args.output/name).mkdir()
    record=verify_policy(args.dataset,args.policy_dir,args.source_root,'square')
    score_identity=load_bundle(args.scores/'score-models.pt',record['sha256'])[2]
    if score_identity['task']!='square':raise ValueError('Wrong score task')
    identity=dict(task='square',policy_checkpoint_sha256=record['sha256'],score_models_sha256=file_sha256(args.scores/'score-models.pt'),
        policy_settings=score_identity['policy_settings'],collector_sha256=file_sha256(__file__))
    write_json(args.output/'config.json',config);write_json(args.output/'identity.json',identity)
    processes=[];logs=[];start=time.monotonic();reason='workers_ended'
    try:
        for index in range(torch.cuda.device_count()):
            log=(args.output/f'worker-{index}.log').open('w');logs.append(log)
            command=[sys.executable,__file__,'--worker',str(index),'--device',f'cuda:{index}']
            for name in ('dataset','policy_dir','scores','source_root','output'):command+=['--'+name.replace('_','-'),str(getattr(args,name))]
            processes.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT))
        last=-1
        while True:
            for i,process in enumerate(processes):
                if process.poll() is not None:abandon(args.output,i)
            records=finished_prefix(args.output,config)
            if len(records)!=last:
                last=len(records);print('SQUARE CALIBRATION',last,'attempts',sum(r['success'] for r in records),'successes',flush=True)
                write_json(args.output/'progress.json',dict(attempts=last,successes=sum(r['success'] for r in records)))
            if enough(records,config):reason='enough_successes';break
            if time.monotonic()-start>config['hours']*3600:reason='time_limit';break
            if all(p.poll() is not None for p in processes):break
            time.sleep(2)
    finally:
        (args.output/'stop').touch()
        for process in processes:
            try:process.wait(timeout=600)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        for log in logs:log.close()
    records=used_records(finished_prefix(args.output,config),config)
    summary=dict(kind='square_calibration',task='square',identity=identity,status='insufficient_successes',
        attempts=len(records),successes=sum(r['success'] for r in records),stop_reason=reason,collection_seconds=time.monotonic()-start)
    if summary['successes']==200:
        try:
            band,fitted,alarms=calibrate(records,config)
            if not np.isfinite(band.quantile):raise ValueError('Square band is unbounded; not usable')
            band.save(args.output/'band.npz');summary.update(fitted,band_sha256=file_sha256(args.output/'band.npz'))
            plot(args.output/'band.png',band,records,summary['supported_control_steps'],8)
            write_json(args.output/'failed-rollout-alarms.json',{str(k):None if v is None else v*8 for k,v in alarms.items()})
        except Exception as error:summary.update(status='failed',error=str(error),traceback=traceback.format_exc())
    write_json(args.output/'summary.json',summary)
    write_csv(args.output/'episodes.csv',[{k:r.get(k) for k in ('seed','status','success','grasped','lifted','control_steps','wall_seconds','error')} for r in records])
    print('FINAL SQUARE CALIBRATION',summary['status'],flush=True)


if __name__=='__main__':main()
