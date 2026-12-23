"""CPU physics/control smoke test: physical rewind and one scripted engine alarm.

No learned policy, real detector, fitted CP band or manipulation success is
claimed. This validates a separate integration component while training runs.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MPLBACKEND','Agg')
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import traceback

import numpy as np
from PIL import Image
from diagnose_can_replay import make_environment,panel
from sg_recover.calibration import Band
from sg_recover.engine import Config,Method,run_episode
from sg_recover.live_recovery import LiveRecoveryEnvironment
from sg_recover.live_rollout import CanScene
from sg_recover.rewind import rewind_path
from sg_recover.training_data import encode_actions
from sg_recover.training_records import write_json,write_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    metadata=json.loads(args.metadata.read_text())
    if metadata['env_name']!='PickPlaceCan':raise ValueError('Expected Can metadata')
    summary=dict(kind='physical_robot_only_rewind_probe',status='started',training_started=False,
                 learned_policy_loaded=False,real_detector_used=False,real_calibration_used=False,benchmark=False)
    rows=[];adapter=writer=None
    try:
        import imageio.v2 as imageio
        writer=imageio.get_writer(str(args.output/'physical-rewind.mp4'),fps=20,codec='libx264',macro_block_size=1)
        def factory(seed,condition):
            if condition!='nominal':raise ValueError('This smoke test implements only nominal operation')
            random.seed(seed);np.random.seed(seed)
            env,_=make_environment(metadata,200);env.rng=np.random.default_rng(seed)
            random.seed(seed);np.random.seed(seed);scene=CanScene(env);scene.reset();return scene
        def log(row):
            rows.append(row)
            writer.append_data(panel(adapter.last,True))
            with (args.output/'steps.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        adapter=LiveRecoveryEnvironment(factory,lambda x:x,bounds=[[-1.,-1.,.6],[1.,1.,1.7]],budget=120,on_step=log)
        adapter.reset(1103,'nominal');start=adapter.pose()
        Image.fromarray(panel(adapter.last,True)).save(args.output/'initial.png')
        # Move 3 cm laterally through normal absolute commands, then physically return.
        from scipy.spatial.transform import Rotation
        target=np.r_[start.position+np.array([.03,0,0]),Rotation.from_quat(start.quaternion).as_rotvec(),-1.]
        for _ in range(20):
            adapter.before_step(adapter.steps);adapter.step(encode_actions(target))
        rewind_begin=adapter.steps
        for command in rewind_path(adapter.pose(),start,lift=.05,steps_per_leg=10):
            adapter.before_step(adapter.steps);adapter.step_pose(command)
        summary['rewind_motion_steps']=adapter.steps-rewind_begin
        target=np.r_[start.position,Rotation.from_quat(start.quaternion).as_rotvec(),-1.]
        for _ in range(20):
            adapter.before_step(adapter.steps);adapter.step(encode_actions(target))
        summary['physical_control_steps']=adapter.steps
        summary['final_position_error_m']=float(np.linalg.norm(adapter.pose().position-start.position))
        Image.fromarray(panel(adapter.last,True)).save(args.output/'final.png')
        adapter.close();writer.close();writer=None
        write_csv(args.output/'physical-steps.csv',[dict(step=r['step'],kind=r['kind'],
            **{f'eef_{n}':v for n,v in zip('xyz',r['eef_position'])},
            **{f'can_{n}':v for n,v in zip('xyz',r['can_position'])}) for r in rows])
        # Exercise actual recovery-engine control flow with an explicitly SCRIPTED alarm.
        adapter.on_step=None
        class ScriptedModels:
            calls=0
            def detect(self,observation):
                self.calls+=1;return 2. if self.calls==3 else 0.
            def sample(self,observation,count,rng):
                pose=adapter.pose()
                action=np.r_[pose.position,Rotation.from_quat(pose.quaternion).as_rotvec(),pose.gripper]
                return np.tile(encode_actions(action),(count,16,1))
            def score(self,observation,chunks):return np.zeros(len(chunks))
        band=Band(np.zeros(120),np.ones(120),1.,.05)
        result=run_episode(adapter,ScriptedModels(),band,Method.BLIND,1103,
                           config=Config(budget=80))
        write_json(args.output/'scripted-engine-result.json',asdict(result))
        summary['scripted_engine']=dict(steps=result.steps,rewinds=result.rewinds,rewind_steps=result.rewind_steps,
                                       detector='scripted third-monitor alarm; not learned logpZO')
        summary['passed']=bool(summary['rewind_motion_steps']==30 and summary['physical_control_steps']==70
            and summary['final_position_error_m']<.01 and result.steps==80 and result.rewinds==1 and result.rewind_steps==30)
        summary['status']='passed_component_probe' if summary['passed'] else 'failed_component_probe'
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        positions=np.array([r['eef_position'] for r in rows]);objects=np.array([r['can_position'] for r in rows])
        for i,name in enumerate('xyz'):axes[0].plot(positions[:,i],label=name);axes[1].plot(objects[:,i],label=name)
        for ax,title in zip(axes,('Actual robot position (m)','Actual Can position (m), no state rewind')):
            ax.axvspan(20,49,alpha=.15,color='gray');ax.set_title(title);ax.set_xlabel('Cumulative control step');ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(args.output/'rewind-traces.png',dpi=150);fig.savefig(args.output/'rewind-traces.svg');plt.close(fig)
    except Exception as error:
        summary.update(status='error',error=str(error),traceback=traceback.format_exc());raise
    finally:
        if writer is not None:writer.close()
        if adapter is not None:adapter.close()
        write_json(args.output/'summary.json',summary)
        (args.output/'report.md').write_text('# Physical rewind component probe\n\n'+json.dumps(summary,indent=2)+'\n\nNo learned policy or detector was used. The injected alarm and constant band validate wiring only. Objects evolve physically and are never restored. No task-success or real recovery advantage is established. Workspace bounds are explicit probe settings, not a certified collision-free envelope.\n',encoding='utf-8')
        print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
