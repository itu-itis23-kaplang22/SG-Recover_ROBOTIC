"""Audited use of the contributor's scene appearance patch, and paired records."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from sg_recover.demo_look import apply_demonstration_look, recording_has_this_look
from sg_recover.training_records import write_json, write_csv


@contextmanager
def explicit_render_device(suite, device_id=0):
    """EGL device indices are independent of CUDA_VISIBLE_DEVICES remapping."""
    original=suite.make
    def make(*args,**kwargs):
        kwargs['render_gpu_device_id']=device_id
        return original(*args,**kwargs)
    suite.make=make
    try:yield
    finally:suite.make=original


def nonvisual_signature(xml):
    root = ET.fromstring(xml)
    for node in root.iter('texture'):
        if node.get('name') in ('texplane', 'tex-light-gray-plaster'):
            node.attrib.pop('file', None)
    world = root.find('worldbody')
    if world is None: raise ValueError('Missing worldbody')
    for light in list(world.findall('light')): world.remove(light)
    def canonical(node):
        return [node.tag, sorted(node.attrib.items()), (node.text or '').strip(), [canonical(child) for child in node]]
    return hashlib.sha256(json.dumps(canonical(root), separators=(',', ':')).encode()).hexdigest()


def audited_patch(xml, recorded):
    result = apply_demonstration_look(xml) if recorded else xml
    before, after = nonvisual_signature(xml), nonvisual_signature(result)
    if before != after: raise ValueError('Appearance edit changed a non-allowlisted XML field')
    if recorded and not recording_has_this_look(result): raise ValueError('Recorded appearance was not applied')
    return result, dict(nonvisual_sha256=before, only_allowlisted_visual_changes=True,
                        appearance='recorded' if recorded else 'current')


@contextmanager
def audited_appearance(recorded, output):
    # Keep the hook active through resets as well as environment construction.
    from robosuite.environments.manipulation.pick_place import PickPlace
    inherited, own = PickPlace.edit_model_xml, 'edit_model_xml' in vars(PickPlace)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    count = 0
    def edit(self, xml):
        nonlocal count
        current = inherited(self, xml)
        changed, record = audited_patch(current, recorded)
        count += 1; folder = output/f'construction-{count:03d}'; folder.mkdir()
        (folder/'current.xml').write_text(current, encoding='utf-8')
        (folder/'applied.xml').write_text(changed, encoding='utf-8')
        record['compiled_input_sha256'] = hashlib.sha256(changed.encode()).hexdigest()
        record['textures'] = []
        for texture in ET.fromstring(changed).iter('texture'):
            if texture.get('name') not in ('texplane', 'tex-light-gray-plaster'): continue
            path = Path(texture.get('file', ''))
            if not path.is_file(): raise ValueError('Required texture file is missing: '+str(path))
            payload = path.read_bytes(); (folder/path.name).write_bytes(payload)
            record['textures'].append(dict(name=texture.get('name'), file=path.name,
                sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload)))
        write_json(folder/'audit.json', record)
        return changed
    PickPlace.edit_model_xml = edit
    try: yield
    finally:
        if own: PickPlace.edit_model_xml = inherited
        else: del PickPlace.edit_model_xml


def paired_replay_checks(current, recorded, demos):
    import csv
    rows = []
    for demo in demos:
        paths = [Path(folder)/'artifacts/reference'/demo/'steps.csv' for folder in (current, recorded)]
        if not all(path.exists() for path in paths):
            rows.append(dict(demo=demo, comparable=False, passed=False, steps=None, max_abs_difference=None)); continue
        data = []
        for path in paths:
            with path.open(encoding='utf-8') as stream: data.append(list(csv.DictReader(stream)))
        columns = [key for key in data[0][0] if key.startswith(('eef_', 'can_', 'action_', 'finger_joint_'))] if all(data) else []
        comparable = len(data[0]) == len(data[1]) and bool(columns) and all(k in row for row in data[1] for k in columns)
        error = max((abs(float(a[k])-float(b[k])) for a,b in zip(*data) for k in columns), default=0.) if comparable else None
        rows.append(dict(demo=demo, comparable=comparable, passed=comparable and error <= 1e-8,
                         steps=len(data[0]), max_abs_difference=error))
    return rows


def summarize_appearance(output, returncodes):
    output = Path(output); summaries, audits = {}, {}
    demos = ['demo_176', 'demo_152', 'demo_35']
    for mode in ('current', 'recorded'):
        path = output/mode/'artifacts/summary.json'
        if path.exists(): summaries[mode] = json.loads(path.read_text())
        audits[mode] = [json.loads(p.read_text()) for p in sorted((output/mode/'appearance-audit').glob('*/audit.json'))]
    replay = paired_replay_checks(output/'current', output/'recorded', demos)
    # Strict structural checks are necessary but do not alone prove all physics.
    signatures = {mode: [r['nonvisual_sha256'] for r in audits[mode]] for mode in audits}
    structural = bool(signatures['current']) and signatures['current'] == signatures['recorded']
    finished = all(returncodes.get(mode) == 0 and summaries.get(mode, {}).get('status') == 'completed_diagnostic' for mode in ('current','recorded'))
    rows = []
    for mode, summary in summaries.items():
        metrics = next((r for r in summary['offline_metrics'] if r['input']=='live_rgb' and r['sampler_steps']==100), {})
        rows.append(dict(appearance=mode, reference_successes=summary['successful_reference_controls'],
            policy_successes=summary['policy_successes'], completed_policy_episodes=summary['completed_policy_episodes'],
            grasped_episodes=sum(bool(r.get('grasped')) for r in summary['policies']),
            position_error_cm=metrics.get('mean_position_error_cm'), rotation_error_deg=metrics.get('mean_rotation_error_deg')))
    good = finished and structural and all(r['passed'] for r in replay)
    result = dict(kind='paired_can_appearance_diagnostic', status='completed_paired_diagnostic' if good else 'incomplete_or_control_mismatch',
        returncodes=returncodes, nonvisual_xml_matches=structural, replay_state_traces_match=all(r['passed'] for r in replay),
        rows=rows, replay_checks=replay, training_started=False, benchmark=False,
        limits='Three fit starts; no causal proof beyond controlled appearance sensitivity; no final benchmark claim')
    write_json(output/'appearance-summary.json', result)
    if rows: write_csv(output/'appearance-summary.csv', rows)
    write_csv(output/'physics-replay-checks.csv', replay)
    if rows:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,3,figsize=(12,4))
        for ax,key,title in zip(axes,('policy_successes','grasped_episodes','position_error_cm'),
                               ('Policy successes / 3','Grasped episodes / 3','Live-RGB predicted position error (cm)')):
            usable = [r for r in rows if r[key] is not None]
            ax.bar([r['appearance'] for r in usable],[r[key] for r in usable]);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(output/'appearance-comparison.png',dpi=150);fig.savefig(output/'appearance-comparison.svg');plt.close(fig)
    text='# Paired current versus recorded Can appearance\n\n'+json.dumps(result,indent=2)+'\n\n'
    text+='Checkpoint, starts, policy-noise schedule, FP32, 100-step live sampler and dynamics XML are fixed. Compare both cameras and raw actions as well as task outcomes. A visually closer image need not improve manipulation. Controls verify allowlisted XML fields and measured replay state traces; they are not a universal simulator equivalence proof. Original full outputs, predictions and videos are under each appearance folder.\n'
    (output/'report.md').write_text(text,encoding='utf-8')
    return result
