"""Square replay preflight and live snapshot worker; preserve every trial and video."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0')
os.environ.setdefault('LP_NUM_THREADS','1')
import argparse
import json
from pathlib import Path
import random
import sys
import time
import traceback

import h5py
import numpy as np
import torch
from PIL import Image
from evaluate_policy_pilot import make_environment,frame_panel
from sg_recover.appearance_records import explicit_render_device
from sg_recover.fast_policy import build_policy,load_weights,sample_actions
from sg_recover.live_rollout import run_can_episode,replay_actions
from sg_recover.square_scene import SquareScene,square_demonstration_look,apply_square_start
from sg_recover.training_records import write_csv,write_json
from sg_recover.demo_look import recording_has_this_look
from live_evaluator import atomic_json


def seeded_square(metadata,seed,budget=400,look=True):
    if metadata['env_name']!='NutAssemblySquare':raise ValueError('Square environment metadata required')
    import robosuite as suite
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    with explicit_render_device(suite,0),square_demonstration_look(look):env,_=make_environment(metadata,budget)
    env.rng=np.random.default_rng(seed);random.seed(seed);np.random.seed(seed)
    return SquareScene(env)


def evaluate(policy,metadata,seed,request,device,folder):
    import imageio.v2 as imageio
    record=dict(seed=seed,status='error',success=False,grasped=False,lifted=False,minimum_reach_m=None)
    scene=writer=None;rows=[]
    try:
        scene=seeded_square(metadata,seed,request['max_steps'],request['demonstration_look'])
        writer=imageio.get_writer(str(folder/f'seed-{seed}.mp4'),fps=5,codec='libx264',macro_block_size=1)
        def predict(obs):
            values={k:torch.from_numpy(v).to(device) for k,v in obs.items()}
            with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                return sample_actions(policy,values,request['sampler_steps']).float().cpu().numpy()[0]
        result,rows=run_can_episode(scene,predict,max_steps=request['max_steps'],
            on_frame=lambda obs,step:writer.append_data(frame_panel(obs)))
        if 'maximum_can_rise_m' in result:result['maximum_square_rise_m']=result.pop('maximum_can_rise_m')
        record.update(result,status='completed')
        Image.fromarray(frame_panel(scene.observe())).save(folder/f'seed-{seed}-final.png')
    except Exception as error:record.update(error=str(error),traceback=traceback.format_exc())
    finally:
        if writer is not None:writer.close()
        if scene is not None:scene.environment.close()
        if rows:write_csv(folder/f'seed-{seed}-steps.csv',
            [{k.replace('can_','square_'):v for k,v in row.items()} for row in rows])
    return record


def replay_gate(dataset,output,count=5):
    output.mkdir(parents=True,exist_ok=False);records=[]
    with h5py.File(dataset/'square/ph/image_abs.hdf5','r') as file:
        metadata=json.loads(file['data'].attrs['env_args'])
        demos=json.loads((dataset/'splits/square.json').read_text())['fit'][:count]
        for index,demo in enumerate(demos):
            scene=writer=None;row=dict(demo=demo,status='error',valid=False,success=False)
            try:
                trajectory=file['data'][demo]
                xml=trajectory.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                if not recording_has_this_look(xml):raise ValueError('Square recorded appearance differs; inspect model_file before training')
                scene=seeded_square(metadata,42000+index);scene.reset()
                apply_square_start(scene,xml,trajectory['states'][0]);obs=scene.observe()
                error=float(np.linalg.norm(obs['robot0_eef_pos']-trajectory['obs/robot0_eef_pos'][0]))
                row.update(start_eef_error_m=error,valid=error<.01)
                Image.fromarray(frame_panel(obs)).save(output/f'{demo}-initial.png')
                row.update(replay_actions(scene,trajectory['actions'][:],trajectory['obs/robot0_eef_pos'][:]),status='completed')
            except Exception as error:row.update(error=str(error),traceback=traceback.format_exc())
            finally:
                if scene is not None:scene.environment.close()
                records.append(row);write_json(output/f'{demo}.json',row)
            print('SQUARE REPLAY',demo,row['status'],'valid',row['valid'],'success',row['success'],flush=True)
    valid=[r for r in records if r['status']=='completed' and r['valid']]
    successes=sum(r['success'] for r in valid)
    verdict='simulator_usable' if len(valid)>=max(1,count//2) and successes else 'simulator_mismatch' if len(valid)>=max(1,count//2) else 'inconclusive'
    write_json(output/'summary.json',dict(verdict=verdict,task='square',records=records,valid=len(valid),successes=successes))
    return verdict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-root',type=Path);p.add_argument('--exchange',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--once',action='store_true')
    p.add_argument('--replay',action='store_true');args=p.parse_args()
    if args.replay:return int(replay_gate(args.dataset,args.output)!='simulator_usable')
    sys.path.insert(0,str(args.source_root));torch.set_num_threads(1);device=torch.device(args.device)
    torch.cuda.set_device(device)
    with h5py.File(args.dataset/'square/ph/image_abs.hdf5','r') as file:metadata=json.loads(file['data'].attrs['env_args'])
    policy=None;finished=None
    while not (args.exchange/'stop').exists():
        path=args.exchange/'request.json'
        if path.exists():
            request=json.loads(path.read_text())
            if request['id']!=finished:
                folder=args.output/request['id'];folder.mkdir(exist_ok=True)
                state=torch.load(request['weights'],map_location='cpu',weights_only=True)['ema']
                if policy is None:policy=build_policy(args.source_root,'square',state,device)
                else:load_weights(policy,state,device)
                policy.eval().requires_grad_(False);del state
                for seed in request['seeds'][args.worker::args.workers]:
                    row=evaluate(policy,metadata,seed,request,device,folder)
                    atomic_json(folder/f'seed-{seed}.json',row)
                    print(request['id'],seed,row['status'],'success',row['success'],flush=True)
                finished=request['id']
                if args.once:return
        time.sleep(1)


if __name__=='__main__':raise SystemExit(main())
