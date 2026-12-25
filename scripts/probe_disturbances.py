"""No-input CPU test of five scenario components during physical rewind."""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MPLBACKEND','Agg')
import argparse,json,random,traceback,sys
from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from diagnose_can_replay import make_environment,panel
from sg_recover.disturbances import CONDITIONS,ProbeDisturbances,DisturbedCanScene
from sg_recover.rewind import Pose,rewind_path
from sg_recover.training_records import write_json,write_csv,file_sha256


def checks(condition,events,rows,config):
    result=dict(control_steps=len(rows)==100,rewind_steps=sum(r['motion']=='rewind' for r in rows)==30)
    if condition=='nominal':result['no_events']=not events
    elif condition in ('object_displacement','initial_pose_shift'):
        expected='one_time_object_displacement' if condition=='object_displacement' else 'initial_pose_shift'
        selected=[e for e in events if e['kind']==expected]
        result['exactly_one_translation']=len(selected)==1
        if selected:
            delta=config.object_translation if condition=='object_displacement' else config.initial_translation
            result['correct_translation']=bool(np.allclose(np.asarray(selected[0]['after'])[:3]-np.asarray(selected[0]['before'])[:3],delta,rtol=0,atol=1e-12))
            result['correct_onset']=selected[0]['cumulative_step']==(config.onset if condition=='object_displacement' else 0)
    elif condition=='gripper_open':
        actual=[r['cumulative_step'] for r in rows if r['applied_gripper']!=r['requested_gripper']]
        result['exact_fault_window']=actual==list(range(config.onset,config.onset+config.gripper_duration))
        result['open_commands_only']=all(r['applied_gripper']==-1 for r in rows if r['cumulative_step'] in actual)
    elif condition=='camera_shift':
        selected=[e for e in events if e['kind']=='persistent_camera_shift']
        result['one_camera_edit']=len(selected)==1
        if selected:
            delta=np.asarray(selected[0]['after'])-np.asarray(selected[0]['before'])
            result['correct_camera_shift']=bool(np.allclose(delta,[0,0,config.camera_up],rtol=0,atol=1e-12))
        positions=np.asarray([[r['camera_'+k] for k in 'xyz'] for r in rows])
        result['persistent_camera_position']=bool(np.allclose(positions,positions[0],rtol=0,atol=1e-12))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    metadata=json.loads(args.metadata.read_text());config=ProbeDisturbances();records=[]
    write_json(args.output/'config.json',dict(status='component_probe_only',seed=1103,conditions=CONDITIONS,
        control_steps=100,rewind_start=40,rewind_steps=30,disturbances=asdict(config),initial_pose_ood_verified=False))
    write_json(args.output/'runtime.json',dict(python=sys.version,packages={k:version(k) for k in ('robosuite','mujoco','numpy','scipy','Pillow','imageio')},
        script_sha256=file_sha256(__file__),learned_policy_loaded=False,training_started=False))
    try:
        for condition in CONDITIONS:
            folder=args.output/condition;folder.mkdir();scene=writer=None;rows=[]
            record=dict(condition=condition,status='started',passed=False)
            try:
                import imageio.v2 as imageio
                random.seed(1103);np.random.seed(1103)
                env,configuration=make_environment(metadata,110);env.rng=np.random.default_rng(1103)
                from sg_recover.live_rollout import CanScene
                scene=DisturbedCanScene(CanScene(env),condition,config)
                random.seed(1103);np.random.seed(1103);observation=scene.reset()
                write_json(folder/'specification.json',scene.specification())
                initial=Pose(observation['robot0_eef_pos'],observation['robot0_eef_quat_site'],1.)
                camera=env.sim.model.camera_name2id('agentview')
                Image.fromarray(panel(observation,True)).save(folder/'initial.png')
                writer=imageio.get_writer(str(folder/'motion.mp4'),fps=20,codec='libx264',macro_block_size=1)
                commands=None
                with (folder/'steps.jsonl').open('w') as log:
                    for step in range(100):
                        motion='hold'
                        if step==40:
                            pose=Pose(observation['robot0_eef_pos'],observation['robot0_eef_quat_site'],1.)
                            commands=iter(rewind_path(pose,initial,lift=.05,steps_per_leg=10))
                        if 40<=step<70:
                            target=next(commands);motion='rewind'
                        else:target=initial
                        requested=np.r_[target.position,Rotation.from_quat(target.quaternion).as_rotvec(),target.gripper]
                        _,done=scene.step(requested);observation=scene.observe()
                        row=dict(cumulative_step=step,control_step=step+1,motion=motion,
                            requested_gripper=float(requested[6]),applied_gripper=float(scene.last_applied[6]),
                            finger_0=float(observation['robot0_gripper_qpos'][0]),finger_1=float(observation['robot0_gripper_qpos'][1]),
                            contacts=int(env.sim.data.ncon),grasped=scene.grasped())
                        for key,value in [('eef',observation['robot0_eef_pos']),('can',scene.can_position()),('camera',env.sim.data.cam_xpos[camera])]:
                            row.update({key+'_'+k:float(v) for k,v in zip('xyz',value)})
                        log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();rows.append(row)
                        writer.append_data(panel(observation,True))
                        if (step+1)%20==0:print(condition,step+1,'/100',flush=True)
                        if done:break
                Image.fromarray(panel(observation,True)).save(folder/'final.png')
                result=checks(condition,scene.events,rows,config)
                record.update(status='completed_component_probe',passed=all(result.values()),checks=result,events=scene.events,
                    control_steps=len(rows),task_success=scene.success())
            except Exception as error:record.update(status='error',error=str(error),traceback=traceback.format_exc())
            finally:
                if writer is not None:writer.close()
                if scene is not None:
                    record.setdefault('events',scene.events)
                    scene.environment.close()
                if rows:write_csv(folder/'steps.csv',rows)
                write_json(folder/'result.json',record);records.append(record)
                write_json(args.output/'summary.json',dict(status='running',records=records))
                try:
                    if rows:
                        import matplotlib.pyplot as plt
                        fig,axes=plt.subplots(1,3,figsize=(14,4))
                        for k in 'xyz':axes[0].plot([r['can_'+k] for r in rows],label=k)
                        axes[0].set_title('Actual Can position (m)');axes[0].legend()
                        axes[1].plot([r['requested_gripper'] for r in rows],label='requested');axes[1].plot([r['applied_gripper'] for r in rows],label='applied');axes[1].set_title('Gripper command');axes[1].legend()
                        axes[2].plot([r['camera_z'] for r in rows]);axes[2].set_title('Agentview world z (m)')
                        for ax in axes:ax.axvspan(40,69,color='gray',alpha=.15);ax.set_xlabel('Cumulative control step (zero based)');ax.grid(alpha=.2)
                        fig.tight_layout();fig.savefig(folder/'traces.png',dpi=150);fig.savefig(folder/'traces.svg');plt.close(fig)
                except Exception as error:write_json(folder/'plot-error.json',dict(error=str(error)))
    finally:
        result=dict(kind='can_disturbance_component_probe',status='passed_component_probe' if len(records)==5 and all(r['passed'] for r in records) else 'incomplete_or_failed_component_probe',
            records=records,training_started=False,learned_policy_loaded=False,benchmark=False,main_protocol_locked=False,
            limits='Scripted hold/rewind motion only; initial shift OOD membership and collision-free placement not established')
        write_json(args.output/'summary.json',result)
        write_csv(args.output/'conditions.csv',[{k:r.get(k) for k in ('condition','status','passed','control_steps','task_success','error')} for r in records])
        (args.output/'report.md').write_text('# Disturbance component probe\n\n'+json.dumps(result,indent=2)+'\n\nThese are provisional mechanics checks, not learned recovery results or a locked experiment grid. Both one-time disturbances occur during physical rewind, so the event clock cannot be reset by task-phase rewind. Camera and object shifts persist through observation refreshes.\n',encoding='utf-8')
        print('FINAL STATUS:',result['status'],flush=True)


if __name__=='__main__':main()
