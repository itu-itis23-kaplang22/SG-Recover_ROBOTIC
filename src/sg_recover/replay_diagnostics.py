"""Framework-free alignment checks and reports for the Can interface diagnostic."""
import base64
import html
from pathlib import Path

import numpy as np

from sg_recover.training_records import write_csv, write_json

DEFAULT_TOLERANCES=dict(eef_position_m=.01,eef_orientation_deg=5.,gripper_joint_m=.002,
                        can_position_m=.01,can_orientation_deg=5.)


def quaternion_error_degrees(left,right):
    """Geodesic orientation difference; both quaternions must use the same ordering."""
    a,b=np.asarray(left,float),np.asarray(right,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite(np.r_[a,b]).all():
        raise ValueError('Expected two finite quaternions')
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    if min(na,nb)<1e-8:raise ValueError('Zero quaternion')
    return float(np.rad2deg(2*np.arccos(np.clip(abs(np.dot(a/na,b/nb)),0,1))))


def compare_start(recorded,live,can_target,can_actual,tolerances=None):
    limits=dict(DEFAULT_TOLERANCES if tolerances is None else tolerances)
    for key,shape in (('robot0_eef_pos',(3,)),('robot0_eef_quat',(4,)),('robot0_gripper_qpos',(2,))):
        if np.asarray(recorded[key]).shape!=shape or np.asarray(live[key]).shape!=shape:
            raise ValueError('Invalid start observation shape: '+key)
        if not np.isfinite(recorded[key]).all() or not np.isfinite(live[key]).all():
            raise ValueError('Nonfinite start observation: '+key)
    target,actual=np.asarray(can_target,float),np.asarray(can_actual,float)
    if target.shape!=(7,) or actual.shape!=(7,) or not np.isfinite(np.r_[target,actual]).all():
        raise ValueError('Expected finite Can free-joint poses')
    values=dict(eef_position_m=float(np.linalg.norm(np.asarray(live['robot0_eef_pos'])-recorded['robot0_eef_pos'])),
        eef_orientation_deg=quaternion_error_degrees(recorded['robot0_eef_quat'],live['robot0_eef_quat']),
        gripper_joint_m=float(np.max(np.abs(np.asarray(live['robot0_gripper_qpos'])-recorded['robot0_gripper_qpos']))),
        can_position_m=float(np.linalg.norm(actual[:3]-target[:3])),
        can_orientation_deg=quaternion_error_degrees(target[3:],actual[3:]))
    passed={key:values[key]<=limits[key] for key in values}
    return dict(matched=all(passed.values()),errors=values,passed=passed,tolerances=limits,
        scope='Named robot/gripper/Can start transfer; full legacy scene/controller equivalence is not established')


def replay_summary(records,requested):
    complete=[r for r in records if r['status']=='completed']
    matched=[r for r in complete if r.get('start',{}).get('matched') and r.get('recorded_success') is True]
    successes=sum(r.get('success',False) for r in matched)
    if len(complete)!=requested or len(matched)!=requested:verdict='inconclusive_start_or_replay'
    elif successes:verdict='replay_success_observed'
    else:verdict='replay_failed_under_tested_mapping'
    return dict(kind='can_interface_replay_diagnostic',verdict=verdict,requested=requested,
        completed=len(complete),matched_successful_demonstration_starts=len(matched),replay_successes=successes,
        training_started=False,policy_loaded=False,gpu_required=False,automatic_training_authorized=False,
        records=records,limits='Open-loop named-state transfer is a diagnostic, not an exact legacy reproduction or a policy benchmark')


def named_velocities(xml,state):
    from sg_recover.live_rollout import joint_layout,modern_joint_name
    layout,nq,nv=joint_layout(xml);state=np.asarray(state,float)
    if state.shape!=(1+nq+nv,) or not np.isfinite(state).all():raise ValueError('Invalid recorded simulator state')
    address=1+nq;result={}
    for name,where in layout.items():
        width={7:6,4:3,1:1}[where.stop-where.start]
        result[modern_joint_name(name)]=state[address:address+width].copy();address+=width
    return result


def write_replay_report(output,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    write_json(output/'summary.json',summary)
    rows=[]
    for r in summary['records']:
        errors=r.get('start',{}).get('errors',{})
        rows.append(dict(demo=r['demo'],status=r['status'],recorded_success=r.get('recorded_success'),
            start_matched=r.get('start',{}).get('matched',False),replay_success=r.get('success'),
            control_steps=r.get('control_steps'),grasped=r.get('grasped'),maximum_can_rise_m=r.get('maximum_can_rise_m'),
            eef_position_error_m=errors.get('eef_position_m'),eef_orientation_error_deg=errors.get('eef_orientation_deg'),
            gripper_joint_error_m=errors.get('gripper_joint_m'),can_joint_position_error_m=errors.get('can_position_m'),
            median_target_tracking_error_m=r.get('median_target_tracking_error_m'),
            median_recorded_eef_error_m=r.get('median_recorded_eef_error_m'),error=r.get('error')))
    write_csv(output/'replay-table.csv',rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,('eef_position_error_m','maximum_can_rise_m'),
                            ('Initial end-effector position difference (m)','Maximum Can rise during replay (m)')):
        available=[r for r in rows if r[key] is not None]
        if available:ax.bar([r['demo'] for r in available],[r[key] for r in available])
        else:ax.text(.5,.5,'No completed measurement',ha='center',transform=ax.transAxes)
        ax.set_title(title);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(output/'replay-dashboard.png',dpi=150);fig.savefig(output/'replay-dashboard.svg');plt.close(fig)
    lines=['# Can interface diagnostic: recorded actions, no learned policy','',
        'Verdict: '+summary['verdict'],'',
        'No training is started by this notebook, for any verdict. Review the records before deciding what to change.',
        'Starts are checked for end-effector position/orientation, finger joints and Can free-joint pose. '
        'Thresholds are diagnostic settings, not a proof of complete scene/dynamics equivalence.',
        'Named initial velocities are transferred; robot/gripper/Can joints are the explicitly restored subset. '
        'Legacy XML is recorded but never loaded blindly into the modern simulator. Controller hidden state, '
        'static geometry and remaining scene elements are not reconstructed from the old XML.', '',
        '| Demo | Recorded success | Status | Start matched | Replay success | Steps |',
        '| --- | --- | --- | --- | --- | --- |']
    for r in rows:lines.append(f"| {r['demo']} | {r['recorded_success']} | {r['status']} | {r['start_matched']} | {r['replay_success']} | {r['control_steps']} |")
    lines+=['','## Interpretation','',
        '- Inconclusive: missing state/model fields, replay errors, unverified demonstration labels or failed start alignment. Fix/inspect these before a long training run.',
        '- Replay failure under the tested mapping: investigate controller/frame/scene/dynamics differences. Open-loop failure alone does not isolate one cause.',
        '- Replay success observed: recorded actions succeeded in at least one checked start. Then compare policy behavior from equally controlled starts; do not infer a policy success rate from this replay.',
        '- Grasp contact, actual finger joint positions, object position/height and target tracking are recorded separately from raw gripper commands.',
        '- Stored-reference videos always show the original recorded RGB, without a row flip; live OpenGL RGB is row-reversed exactly once for display.', '',
        '![Replay dashboard](replay-dashboard.png)','']
    for r in summary['records']:
        demo=r['demo']
        if (output/demo/'start-comparison.png').exists():lines.append(f'![{demo} stored above live]({demo}/start-comparison.png)')
        if (output/demo/'tracking.png').exists():lines.append(f'![{demo} telemetry]({demo}/tracking.png)')
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    parts=['<!doctype html><meta charset="utf-8"><title>Can replay diagnostic</title>',
        '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto}pre{white-space:pre-wrap}img{max-width:100%}</style>',
        '<pre>'+html.escape('\n'.join(s for s in lines if not s.startswith('![')))+'</pre>']
    for p in sorted(output.rglob('*.png')):
        parts.append('<h2>'+html.escape(p.relative_to(output).as_posix())+'</h2><img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">')
    (output/'report.html').write_text('\n'.join(parts),encoding='utf-8')
