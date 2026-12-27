"""First real frozen-policy/score/band integration: seven methods, nominal pilot."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0')
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('LP_NUM_THREADS','2')
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import traceback

import h5py
import numpy as np
import torch

from sg_recover.appearance_records import explicit_render_device
from sg_recover.calibration import Band
from sg_recover.engine import Method,Config,run_episode
from sg_recover.fast_policy import build_policy
from sg_recover.live_recovery import LiveRecoveryEnvironment
from sg_recover.recovery_inputs import POLICY_SHA256,SCORES_SHA256,verify_calibration
from sg_recover.scores import FrozenScoreModels
from sg_recover.training_records import file_sha256,write_json,write_csv
from train_score_models import verify_policy
from live_evaluator import seeded_scene
from diagnose_can_replay import panel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','policy-dir','scores','calibration','source-root','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    records=[];seeds=[30000,30001]
    summary=dict(kind='real_can_recovery_integration_pilot',status='started',seeds=seeds,condition='nominal',
                 methods=[m.value for m in Method],planned_episodes=14,training_started=False,main_benchmark=False)
    try:
        if not torch.cuda.is_available():raise RuntimeError('Enable GPU for the full policy and scores')
        sys.path.insert(0,str(args.source_root));torch.set_num_threads(2)
        record=verify_policy(args.dataset,args.policy_dir,args.source_root,'can')
        if record['sha256']!=POLICY_SHA256 or file_sha256(args.scores/'score-models.pt')!=SCORES_SHA256:
            raise ValueError('Attach the selected SG-10 policy and SG-09 scores')
        state=torch.load(args.policy_dir/'best.pt',map_location='cpu',weights_only=True)
        if state.get('kind')!='ema_policy_weights' or state['identity']!=record['identity']:raise ValueError('Weight identity mismatch')
        device=torch.device('cuda:0');policy=build_policy(args.source_root,'can',state['ema'],device)
        del state;policy.eval().requires_grad_(False)
        models,identity=FrozenScoreModels.from_bundle(args.scores/'score-models.pt',policy,POLICY_SHA256)
        settings=identity['policy_settings']
        if settings!=dict(sampler_steps=20,sample_autocast=True,demonstration_look=True):raise ValueError('Unexpected selected-policy settings')
        calibration=verify_calibration(args.calibration,POLICY_SHA256,SCORES_SHA256,settings,seeds)
        band=Band.load(args.calibration/'band.npz')
        if len(band.mean)!=400 or not np.isfinite(band.quantile):raise ValueError('Expected a finite 400-control-step band')
        with h5py.File(args.dataset/'can/ph/image_abs.hdf5','r') as file:metadata=json.loads(file['data'].attrs['env_args'])
        if metadata['env_name']!='PickPlaceCan':raise ValueError('Expected Can source metadata')
        write_json(args.output/'identity.json',dict(policy_sha256=POLICY_SHA256,scores_sha256=SCORES_SHA256,
            band_sha256=calibration['band_sha256'],policy_settings=settings,config=asdict(Config()),
            workspace_bounds=[[-1.,-1.,.6],[1.,1.,1.7]],runner_sha256=file_sha256(__file__),
            history='latest two physical observations; first frame repeated',renderer_device=0))
        import imageio.v2 as imageio
        import robosuite as suite
        for seed in seeds:
            for method in Method:
                folder=args.output/f'{seed}-{method.value}';folder.mkdir()
                row=dict(seed=seed,method=method.value,status='started',success=False)
                records.append(row);write_json(args.output/'episodes.json',records)
                adapter=writer=None
                try:
                    writer=imageio.get_writer(str(folder/'rollout.mp4'),fps=20,codec='libx264',macro_block_size=1)
                    def factory(s,condition):
                        if condition!='nominal':raise ValueError('This pilot is nominal only')
                        with explicit_render_device(suite,0):scene=seeded_scene(metadata,s,400,True)
                        scene.reset();return scene
                    def transform(batch):return {k:torch.from_numpy(v).to(device) for k,v in batch.items()}
                    def unnormalize(action):
                        with torch.no_grad():return policy.normalizer['action'].unnormalize(torch.as_tensor(action,dtype=torch.float32,device=device)[None]).cpu().numpy()[0]
                    with (folder/'physical-steps.jsonl').open('w') as log:
                        def physical(record):
                            record.update(eef_body_quaternion=np.asarray(adapter.last['robot0_eef_quat']).tolist(),
                                eef_site_quaternion=np.asarray(adapter.last['robot0_eef_quat_site']).tolist(),
                                gripper_joint_positions=np.asarray(adapter.last['robot0_gripper_qpos']).tolist())
                            log.write(json.dumps(record,allow_nan=False)+'\n');log.flush()
                            writer.append_data(panel(adapter.last,True))
                        adapter=LiveRecoveryEnvironment(factory,unnormalize,bounds=[[-1,-1,.6],[1,1,1.7]],
                            budget=400,transform=transform,on_step=physical)
                        result=run_episode(adapter,models,band,method,seed,config=Config())
                    write_json(folder/'engine-result.json',asdict(result))
                    row.update(status='completed',success=result.success,steps=result.steps,rewinds=result.rewinds,
                               rewind_steps=result.rewind_steps,alarms=result.alarms,reason=result.reason,wall_seconds=result.wall_seconds)
                except Exception as error:row.update(status='error',error=str(error),traceback=traceback.format_exc())
                finally:
                    if writer is not None:writer.close()
                    if adapter is not None:adapter.close()
                    write_json(folder/'episode.json',row);write_json(args.output/'episodes.json',records)
                print(seed,method.value,row['status'],'success',row['success'],flush=True)
        summary['status']='completed_integration_pilot' if all(r['status']=='completed' for r in records) else 'pilot_has_errors'
    except Exception as error:
        summary.update(status='failed',error=str(error),traceback=traceback.format_exc());raise
    finally:
        summary['episodes']=records;write_json(args.output/'summary.json',summary)
        table=[{k:r.get(k) for k in ('seed','method','status','success','steps','rewinds','rewind_steps','alarms','reason','wall_seconds','error')} for r in records]
        if table:write_csv(args.output/'episodes.csv',table)
        if records:
            try:
                import matplotlib.pyplot as plt
                labels=[m.value for m in Method];fig,axes=plt.subplots(2,2,figsize=(14,8))
                for ax,key,title in zip(axes.flat,('success','error','steps','rewinds'),
                    ('Successes (two planned episodes per method)','Episode errors','Mean completed control steps','Total completed rewinds')):
                    values=[]
                    for method in labels:
                        group=[r for r in records if r['method']==method];valid=[r for r in group if r['status']=='completed']
                        values.append(sum(r['status']=='error' for r in group) if key=='error' else
                            sum(r['success'] for r in valid) if key=='success' else
                            float(np.mean([r['steps'] for r in valid])) if key=='steps' and valid else
                            sum(r['rewinds'] for r in valid) if key=='rewinds' else 0.)
                    ax.bar(labels,values);ax.set_title(title);ax.tick_params(axis='x',rotation=35);ax.grid(axis='y',alpha=.2)
                fig.suptitle('Nominal integration pilot: inspect errors/completion before interpretation')
                fig.tight_layout();fig.savefig(args.output/'pilot-dashboard.png',dpi=150);fig.savefig(args.output/'pilot-dashboard.svg');plt.close(fig)
            except Exception as error:write_json(args.output/'plot-error.json',dict(error=str(error)))
        (args.output/'report.md').write_text('# Real Can recovery integration pilot\n\n'+summary['status']+'\n\nTwo nominal pilot seeds across seven methods. No training, disturbances or final benchmark. Errors remain explicit and are not dropped from denominators. A no-alarm episode does not exercise physical rewind. Alarm coverage after intervention must be evaluated empirically.\n',encoding='utf-8')


if __name__=='__main__':main()
