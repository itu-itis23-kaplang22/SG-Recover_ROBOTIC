"""CPU-only modern Can replay diagnostic with checked starts, telemetry and videos."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('MPLBACKEND','Agg')

import argparse
import json
from pathlib import Path
import random
import sys
import traceback
from importlib.metadata import version

import h5py
import numpy as np

from sg_recover.live_rollout import CanScene,apply_recorded_start,modern_joint_name,recorded_joint_positions
from sg_recover.policy_pilot import controller_configuration
from sg_recover.replay_diagnostics import compare_start,named_velocities,replay_summary,write_replay_report
from sg_recover.training_data import RGB_KEYS
from sg_recover.training_records import file_sha256,write_csv,write_json


def make_environment(metadata, max_steps):
    import robosuite as suite
    import robosuite.macros as macros
    # Pin the raw renderer convention; ObservationHistory performs exactly
    # one OpenGL -> stored-dataset OpenCV row conversion before inference.
    macros.IMAGE_CONVENTION = 'opengl'
    from robosuite.controllers import load_composite_controller_config
    controller = controller_configuration(metadata, load_composite_controller_config(controller='BASIC'))
    original = metadata['env_kwargs']
    kwargs = {key: original[key] for key in ('robots', 'use_object_obs', 'control_freq', 'reward_shaping') if key in original}
    kwargs.update(controller_configs=controller, has_renderer=False, has_offscreen_renderer=True,
                  use_camera_obs=True, camera_names=['agentview', 'robot0_eye_in_hand'],
                  camera_heights=84, camera_widths=84, horizon=max_steps, ignore_done=False, hard_reset=False)
    return suite.make(env_name=metadata['env_name'], **kwargs), kwargs


def panel(observation,raw):
    images=[np.asarray(observation[key]) for key in RGB_KEYS]
    if any(v.shape!=(84,84,3) or v.dtype!=np.uint8 for v in images):raise ValueError('Expected two uint8 84x84 RGB frames')
    return np.concatenate([value[::-1] if raw else value for value in images],axis=1)


def telemetry(scene,observation,step,action,reference=None):
    hand=np.asarray(observation['robot0_eef_pos']);can=scene.can_position()
    fingers=np.asarray(observation['robot0_gripper_qpos'])
    row=dict(step=step,success=scene.success(),grasped=scene.grasped(),
        contact_count=int(scene.environment.sim.data.ncon),
        reach_m=float(np.linalg.norm(hand-can)),target_tracking_error_m=float(np.linalg.norm(action[:3]-hand)),
        gripper_command=float(action[6]),finger_joint_0_m=float(fingers[0]),finger_joint_1_m=float(fingers[1]),
        recorded_eef_error_m=float(np.linalg.norm(hand-reference)) if reference is not None else None)
    for prefix,values in (('eef',hand),('can',can),('target',action[:3])):
        row.update({prefix+'_'+name:float(value) for name,value in zip('xyz',values)})
    row.update({f'action_{i}':float(value) for i,value in enumerate(action)})
    row.update({f'eef_quat_{i}':float(value) for i,value in enumerate(observation['robot0_eef_quat'])})
    if not all(np.isfinite(v) for v in row.values() if v is not None):raise ValueError('Nonfinite replay telemetry')
    return row


def plot_tracking(directory,rows):
    import matplotlib.pyplot as plt
    if not rows:return
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    steps=[r['step'] for r in rows]
    axes[0,0].plot(steps,[r['target_tracking_error_m'] for r in rows],label='command target')
    available=[r for r in rows if r['recorded_eef_error_m'] is not None]
    if available:axes[0,0].plot([r['step'] for r in available],[r['recorded_eef_error_m'] for r in available],label='recorded next EEF')
    axes[0,0].set(title='End-effector differences',ylabel='Metres');axes[0,0].legend()
    axes[0,1].plot(steps,[r['can_z'] for r in rows]);axes[0,1].set(title='Actual Can height',ylabel='World z (m)')
    axes[1,0].plot(steps,[r['gripper_command'] for r in rows],label='command')
    axes[1,0].plot(steps,[r['finger_joint_0_m'] for r in rows],label='joint 0 (m)')
    axes[1,0].plot(steps,[r['finger_joint_1_m'] for r in rows],label='joint 1 (m)')
    axes[1,0].set_title('Raw command and actual finger joints (different units)');axes[1,0].legend()
    axes[1,1].plot(steps,[r['reach_m'] for r in rows],label='hand-to-Can distance (m)')
    axes[1,1].plot(steps,[float(r['grasped']) for r in rows],label='grasp contact flag')
    axes[1,1].set_title('Reach and grasp (different units)');axes[1,1].legend()
    for ax in axes.flat:ax.set_xlabel('Replayed control step');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(directory/'tracking.png',dpi=150);fig.savefig(directory/'tracking.svg');plt.close(fig)


def one_demo(file,metadata,demo,seed,output,max_steps):
    import imageio.v2 as imageio
    from PIL import Image
    directory=output/demo;directory.mkdir()
    trajectory=file['data'][demo];record=dict(demo=demo,status='started',success=False,recorded_success=None)
    write_json(directory/'episode.json',record)
    scene=writer=None;rows=[]
    try:
        actions=np.asarray(trajectory['actions'][:],dtype=float)
        if actions.ndim!=2 or actions.shape[1]!=7 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError('Expected finite raw 7D absolute actions')
        if 'rewards' in trajectory:record['recorded_success']=bool(np.max(trajectory['rewards'][:])>0)
        # Preserve the reference movie even if this Dataset cannot initialize a simulator.
        obs=trajectory['obs'];length=min(len(actions),min(len(obs[key]) for key in RGB_KEYS))
        with imageio.get_writer(str(directory/'stored-reference.mp4'),fps=20,codec='libx264',macro_block_size=1) as reference_writer:
            for i in range(length):reference_writer.append_data(panel({key:obs[key][i] for key in RGB_KEYS},False))
        if 'states' not in trajectory or 'model_file' not in trajectory.attrs:
            record.update(status='unavailable',error='Dataset lacks recorded simulator states or model_file; reference video retained')
            return record
        xml=trajectory.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else str(xml)
        (directory/'recorded-model.xml').write_text(xml)
        state=np.asarray(trajectory['states'][0]);positions={modern_joint_name(k):v for k,v in recorded_joint_positions(xml,state).items()}
        velocities=named_velocities(xml,state)
        random.seed(seed);np.random.seed(seed)
        env,configuration=make_environment(metadata,max_steps)
        scene=CanScene(env);env.rng=np.random.default_rng(seed)
        random.seed(seed);np.random.seed(seed);scene.reset()
        needed=apply_recorded_start(scene,xml,state)
        for name in needed:
            value=velocities[name];env.sim.data.set_joint_qvel(name,value if len(value)>1 else value[0])
        env.sim.forward()
        observation=scene.observe()
        recorded={key:obs[key][0] for key in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')}
        actual_can=np.asarray(env.sim.data.get_joint_qpos('Can_joint0'))
        record['start']=compare_start(recorded,observation,positions['Can_joint0'],actual_can)
        record.update(restored_joint_names=needed,recorded_velocities_applied=True,
            other_recorded_joints_not_restored=sorted(set(positions)-set(needed)),controller_hidden_state_reconstructed=False)
        Image.fromarray(np.concatenate([panel({key:obs[key][0] for key in RGB_KEYS},False),panel(observation,True)],axis=0)).save(directory/'start-comparison.png')
        comparison={key:float(np.abs(observation[key][::-1].astype(float)-obs[key][0]).mean()) for key in RGB_KEYS}
        record['start_camera_mean_absolute_difference']=comparison
        try:
            modern_xml=env.model.get_xml();(directory/'modern-model.xml').write_text(modern_xml)
        except Exception as error:record['modern_xml_export_error']=str(error)
        cameras={}
        for camera in ('agentview','robot0_eye_in_hand'):
            ident=env.sim.model.camera_name2id(camera)
            cameras[camera]=dict(position=np.asarray(env.sim.data.cam_xpos[ident]).tolist(),
                rotation_matrix=np.asarray(env.sim.data.cam_xmat[ident]).tolist(),fovy=float(env.sim.model.cam_fovy[ident]))
        write_json(directory/'environment.json',dict(source_metadata=metadata,modern_configuration=configuration,
            raw_image_convention='opengl',stored_image_convention='opencv',camera_world=cameras,
            controller_reference_state_note='Robot/gripper/Can joints and velocities transferred; controller hidden state not reconstructed'))
        record['initial_can_world_position']=scene.can_position().tolist()
        writer=imageio.get_writer(str(directory/'replay.mp4'),fps=20,codec='libx264',macro_block_size=1)
        writer.append_data(panel(observation,True));initial_z=scene.can_position()[2]
        with (directory/'steps.jsonl').open('w') as stream:
            for i,action in enumerate(actions[:max_steps]):
                _,done=scene.step(action);observation=scene.observe()
                reference=obs['robot0_eef_pos'][i+1] if i+1<len(obs['robot0_eef_pos']) else None
                row=telemetry(scene,observation,i+1,action,reference)
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();rows.append(row)
                writer.append_data(panel(observation,True))
                if row['success'] or done:break
        Image.fromarray(panel(observation,True)).save(directory/'final.png')
        reference_errors=[r['recorded_eef_error_m'] for r in rows if r['recorded_eef_error_m'] is not None]
        record.update(status='completed',success=any(r['success'] for r in rows),grasped=any(r['grasped'] for r in rows),
            control_steps=len(rows),maximum_can_rise_m=max([0.]+[r['can_z']-initial_z for r in rows]),
            median_target_tracking_error_m=float(np.median([r['target_tracking_error_m'] for r in rows])),
            median_recorded_eef_error_m=float(np.median(reference_errors)) if reference_errors else None)
        try:
            from OpenGL import GL
            write_json(directory/'renderer.json',{name:(GL.glGetString(key) or b'').decode() for name,key in
                (('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION))})
        except Exception as error:record['renderer_export_error']=str(error)
    except Exception as error:
        record.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    finally:
        if writer is not None:
            try:writer.close()
            except Exception as error:record['video_finalize_error']=str(error)
        if scene is not None:
            try:scene.environment.close()
            except Exception as error:record['environment_close_error']=str(error)
        write_json(directory/'episode.json',record)
        if rows:
            write_csv(directory/'steps.csv',rows)
            try:plot_tracking(directory,rows)
            except Exception as error:write_json(directory/'plot-error.json',dict(error=str(error)))
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--count',type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.count<=10:raise ValueError('Use 1–10 debug demonstrations')
    args.output.mkdir(parents=True,exist_ok=False)
    os.environ['NUMBA_CACHE_DIR']=str(args.output/'.cache/numba')
    records=[]
    try:
        write_json(args.output/'runtime.json',dict(python=sys.version,
            packages={key:version(key) for key in ('robosuite','mujoco','numpy','scipy','h5py','numba','Pillow','imageio','imageio-ffmpeg')},
            runner_sha256=file_sha256(__file__),training_started=False,policy_loaded=False))
        manifest=json.loads((args.dataset/'manifest.json').read_text())
        if manifest.get('status')!='prepared':raise ValueError('Attach the prepared demonstration Dataset')
        path=args.dataset/'can/ph/image_abs.hdf5';record=manifest['tasks']['can']
        if path.stat().st_size!=record['file_bytes'] or file_sha256(path)!=record['sha256']:raise ValueError('Can Dataset identity mismatch')
        split=json.loads((args.dataset/'splits/can.json').read_text())
        if (len(split['fit'])!=160 or len(split['validation'])!=40 or len(set(split['fit']))!=160
                or len(set(split['validation']))!=40 or set(split['fit'])&set(split['validation'])):
            raise ValueError('Expected the original disjoint 160/40 split')
        demos=split['fit'][:args.count]
        write_json(args.output/'inputs.json',dict(source_data_sha256=record['sha256'],
            split_sha256=file_sha256(args.dataset/'splits/can.json'),selected_demos=demos,partition='fit',
            purpose='interface debugging, not held-out policy evaluation'))
        with h5py.File(path,'r') as file:
            metadata=json.loads(file['data'].attrs['env_args'])
            if metadata['env_name']!='PickPlaceCan':raise ValueError('Expected Can environment metadata')
            for i,demo in enumerate(demos):
                print('Replay',i+1,'/',len(demos),demo,flush=True)
                records.append(one_demo(file,metadata,demo,12000+i,args.output,400))
                write_json(args.output/'summary.json',replay_summary(records,args.count))
                print(demo,records[-1]['status'],'start matched',records[-1].get('start',{}).get('matched'),
                    'success',records[-1].get('success'),flush=True)
    except Exception as error:
        write_json(args.output/'process-error.json',dict(error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()))
        raise
    finally:
        summary=replay_summary(records,args.count)
        write_json(args.output/'summary.json',summary)
        try:write_replay_report(args.output,summary)
        except Exception as error:write_json(args.output/'report-error.json',dict(error=str(error),traceback=traceback.format_exc()))
        print('DIAGNOSTIC VERDICT:',summary['verdict'],'; no training started',flush=True)


if __name__=='__main__':main()
