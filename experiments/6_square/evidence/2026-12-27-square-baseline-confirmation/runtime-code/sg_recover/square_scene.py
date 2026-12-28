"""Square-specific object access and named replay mapping; no Can state reuse."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
from .demo_look import apply_demonstration_look
from .live_rollout import CanScene, modern_joint_name, recorded_joint_positions


class SquareScene(CanScene):
    """Reuse camera/step mechanics, but explicitly address the square nut."""
    @property
    def nut(self):
        nuts=[nut for nut in self.environment.nuts if nut.name=='SquareNut']
        if len(nuts)!=1:raise ValueError('Expected exactly one SquareNut')
        return nuts[0]

    def can_position(self):
        # Compatibility accessor for the shared object-progress rollout loop.
        return np.asarray(self.environment.sim.data.body_xpos[self.environment.obj_body_id[self.nut.name]]).copy()

    def grasped(self):
        return bool(self.environment._check_grasp(gripper=self.environment.robots[0].gripper,
            object_geoms=self.nut.contact_geoms))


@contextmanager
def square_demonstration_look(enabled=True):
    if not enabled:
        yield;return
    from robosuite.environments.manipulation.nut_assembly import NutAssembly
    inherited=NutAssembly.edit_model_xml;own='edit_model_xml' in vars(NutAssembly)
    NutAssembly.edit_model_xml=lambda self,xml:apply_demonstration_look(inherited(self,xml))
    try:yield
    finally:
        if own:NutAssembly.edit_model_xml=inherited
        else:del NutAssembly.edit_model_xml


def apply_square_start(scene, xml, state):
    recorded={modern_joint_name(k):v for k,v in recorded_joint_positions(xml,state).items()}
    required=[f'robot0_joint{i}' for i in range(1,8)]+[
        'gripper0_right_finger_joint1','gripper0_right_finger_joint2','SquareNut_joint0']
    missing=[key for key in required if key not in recorded]
    if missing:raise ValueError('Recorded Square model lacks required named joints: '+str(missing))
    sim=scene.environment.sim
    for key in required:
        value=recorded[key];sim.data.set_joint_qpos(key,value if len(value)>1 else value[0])
        sim.data.set_joint_qvel(key,np.zeros(6) if len(value)>1 else 0.)
    sim.forward();return required


def verify_square_parent(dataset,parent,source_root):
    """Verify actual Square weights and data/split/source lineage before CUDA use."""
    dataset,parent,source_root=map(Path,(dataset,parent,source_root))
    records=json.loads((parent/'checkpoints.json').read_text(encoding='utf-8'))
    record=records['best'];identity=record['identity']
    if record['kind']!='ema_policy_weights' or identity['task']!='square':raise ValueError('Expected Square EMA weights, not Can')
    required={parent/'best.pt':record['sha256'],dataset/'square/ph/image_abs.hdf5':identity['source_data_sha256'],
        dataset/'splits/square.json':identity['split_sha256'],source_root/'source-manifest.json':identity['source_manifest_sha256']}
    last=records.get('last')
    if last and last.get('kind')=='fast_training_continuation' and (parent/'last.pt').is_file():
        if last['identity']['task']!='square':raise ValueError('Wrong continuation task')
        required[parent/'last.pt']=last['sha256']
    else:last=None
    for path,expected in required.items():
        checksum=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):checksum.update(block)
        actual=checksum.hexdigest()
        if actual!=expected:raise ValueError('Square artifact identity mismatch: '+str(path.name))
    return record,last


def confirmation_analysis(folder,seeds):
    """Paired fresh-start analysis; evaluator errors never become robot failures."""
    from .statistics import paired,wilson
    folder=Path(folder);records={};counts={}
    for stage in ('baseline','confirmation'):
        rows=[]
        for seed in seeds:
            path=folder/stage/f'seed-{seed}.json'
            if path.is_file():
                row=json.loads(path.read_text(encoding='utf-8'))
                if row['seed']!=seed:raise ValueError('Square confirmation seed mismatch')
                records[stage,seed]=row;rows.append(row)
        valid=[r for r in rows if r['status']=='completed'];values=[r['success'] for r in valid]
        counts[stage]=dict(planned=len(seeds),completed=len(valid),errors=sum(r['status']=='error' for r in rows),
            missing=len(seeds)-len(rows),successes=sum(values),success_rate=float(np.mean(values)) if values else None,
            wilson_95=list(wilson(values)) if values else [None,None])
    paired_seeds=[seed for seed in seeds if all(records.get((stage,seed),{}).get('status')=='completed' for stage in counts)]
    effect=paired([records['confirmation',s]['success'] for s in paired_seeds],[records['baseline',s]['success'] for s in paired_seeds]) if paired_seeds else None
    return dict(task='square',counts=counts,paired_seeds=paired_seeds,paired_n=len(paired_seeds),
        missing_or_error_pairs=len(seeds)-len(paired_seeds),after_minus_before=effect,
        limits='Ten fresh starts; selection outcomes are separate. Both snapshots use the same new live settings; not a recovery comparison.')
