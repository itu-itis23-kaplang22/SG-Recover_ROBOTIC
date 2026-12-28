"""Build notebook 15: integrate real selected policy, scores, band and rewind."""
import argparse,ast,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,default=root);source=p.parse_args().source_root
base=json.loads((source/'experiments/3_scores/notebooks/13_calibrate_can_alarm.ipynb').read_text(encoding='utf-8'))
setup=next(''.join(c['source']) for c in base['cells'] if c['cell_type']=='code' and 'EXPECTED_SOURCE =' in ''.join(c['source']))
manifest=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EXPECTED_SOURCE')
embedded={'sg_recover/__init__.py':''}
for name in ('training_data','training_records','statistics','policy_pilot','pilot_reports','fast_policy','live_rollout','demo_look','scores','calibration','ranking','engine','rewind','live_recovery','appearance_records'):
    embedded[f'sg_recover/{name}.py']=(source/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
embedded['sg_recover/input_discovery.py']=(root/'src/sg_recover/input_discovery.py').read_text(encoding='utf-8')
embedded['sg_recover/recovery_inputs.py']=(root/'src/sg_recover/recovery_inputs.py').read_text(encoding='utf-8')
for name in ('evaluate_policy_pilot','live_evaluator','train_score_models','diagnose_can_replay'):
    embedded[name+'.py']=(source/f'scripts/{name}.py').read_text(encoding='utf-8')
embedded['sg_recover/replay_diagnostics.py']=(source/'src/sg_recover/replay_diagnostics.py').read_text(encoding='utf-8')
embedded['run_can_recovery_pilot.py']=(root/'scripts/run_can_recovery_pilot.py').read_text(encoding='utf-8')
cells=[]
def cell(kind,text):
    value=dict(cell_type=kind,id=f'recovery-pilot-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)
cell('markdown','''# SG-Recover: first real Can recovery integration pilot

**GPU T4 x2 (GPU 0 used) · Internet on · private notebook.** Attach four saved inputs:

1. Prepared **SG-Recover Demonstrations** Dataset.
2. **SG-10 version 3**, full output with step-10,300 Can best.pt/checkpoints.json.
3. **SG-09 version 1**, full output with Can score-models.pt.
4. The **completed Can alarm-calibration output**, with calibration/band.npz and summary.json. This is the calibration notebook, not the similarly numbered appearance notebook. A calibration-report ZIP can be unpacked into a private Dataset; preserve its folder tree.

Run the **first code cell only** and check that Dataset, policy, scores and calibration all print **READY**. Download `sg-recover-input-check.zip` if any role is MISSING or AMBIGUOUS. Then use **Save Version → Save & Run All once**. No training or calibration collection is repeated. Exact policy/score hashes, band metadata/hash, sampler settings and disjoint calibration/pilot seeds are checked before any episode.

Two nominal pilot starts (30000/30001), seven methods, at most 400 cumulative physical steps each. Every episode has video, physical JSONL and engine events. The selected model uses recorded scene appearance, 20 sampler steps and fp16 sampling, as recorded by the fitted scores. Rewind uses the actual simulator adapter verified by notebook 14. This is wiring/behavior diagnosis, not a final benchmark or proof of improved recovery. Some nominal episodes may never raise an alarm; inspect events before claiming that a method exercised rewind.

RND ranking has a documented weak validation result. Its pilot outcomes remain evidence even if they are negative. No disturbance conditions, sample-size claim or Can-only change to the full proposal are authorized by this notebook.''')
cell('code','DISCOVERY_SOURCE = '+repr((root/'src/sg_recover/input_discovery.py').read_text(encoding='utf-8'))+'\n'+r'''
from pathlib import Path
from datetime import datetime,timezone
from importlib import metadata
import hashlib,json,os,shutil,subprocess,sys,traceback
working=Path('/kaggle/working')
if not working.is_dir():raise RuntimeError('Import this notebook into Kaggle')
run_root=working/'sg-recover-real-recovery-pilot'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run_root.mkdir(parents=True)
policy_sha='2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd'
scores_sha='25aa9df3f3070187b6bf09ce6a448f8f2fe0cad6f20a2f925a65c67e26802b30'
dataset=policy_dir=scores_dir=calibration_dir=None
discovery_namespace={}
exec(DISCOVERY_SOURCE,discovery_namespace)
discovery=discovery_namespace['discover_inputs']('/kaggle/input',policy_sha,scores_sha)
(run_root/'input-discovery.json').write_text(json.dumps(discovery,indent=2)+'\n')
for role,state in discovery['states'].items():
    print(role.upper()+': '+state.upper())
    for path in discovery['matches'][role]:print('  '+path)
    if state!='ready':print('  '+discovery['hints'][role])
print('Mounted inputs:',discovery['mounted_roots'])
for record in discovery['observed']:
    if not record['accepted']:print('Rejected:',record['role'],record['path'],record['reason'])
INPUTS_OK=discovery['ready']
if INPUTS_OK:dataset,policy_dir,scores_dir,calibration_dir=[Path(discovery['matches'][role][0]) for role in ('dataset','policy','scores','calibration')]
from zipfile import ZipFile,ZIP_DEFLATED
from IPython.display import display,FileLink
input_archive=working/'sg-recover-input-check.zip'
with ZipFile(input_archive,'w',ZIP_DEFLATED) as zipped:zipped.write(run_root/'input-discovery.json','input-discovery.json')
os.chdir(working)
print('Input-check report:');display(FileLink(input_archive.name))
print('Output:',run_root)
def command(arguments,*,env=None):
    result=subprocess.run(list(map(str,arguments)),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    with (run_root/'bootstrap.log').open('a') as log:log.write('$ '+' '.join(map(str,arguments))+'\n'+result.stdout+'\n')
    if result.returncode:raise RuntimeError(result.stdout[-12000:])
    return result.stdout
''')
cell('markdown','## Setup and identity-preserving source loading\n\nUses the current training/calibration bootstrap and hash-checked upstream source from the attached training output. Missing/ambiguous inputs and setup failures reach the ZIP cell.')
body=setup[setup.index('\ntemporary =')+1:]
body=body.replace('sg-recover-calibration-runtime-','sg-recover-recovery-pilot-')
body=body.replace('collect_calibration, check_action_ranking, live_evaluator','run_can_recovery_pilot, live_evaluator')
wrapped='try:\n    if not INPUTS_OK:raise RuntimeError("Attach exactly one Dataset, selected policy, scores and completed calibration")\n    '+body.replace('\n','\n    ')+'\n    SETUP_OK=True\nexcept Exception as error:\n    (run_root/"setup-error.json").write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+"\\n")\n    print("Setup/input failed; continue to the report archive.")\n'
cell('code','EXPECTED_SOURCE = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\nSETUP_OK=False\n'+
    "code_root=run_root/'runtime-code'\nfor name,text in EMBEDDED.items():\n    path=code_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)\n"+
    "(run_root/'runtime-source-hashes.json').write_text(json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in EMBEDDED.items()},indent=2)+'\\n')\n"+wrapped)
cell('markdown','## Fourteen paired nominal episodes\n\nThe real scores and calibrated band drive the existing engine. No object-state rewind is available. Physical commands, reset histories and cumulative budgets use the validated adapter. Every error is retained.')
cell('code',r'''
returncode=None
if SETUP_OK:
    try:
        environment['MUJOCO_EGL_DEVICE_ID']='0'
        returncode=stream([python,code_root/'run_can_recovery_pilot.py','--dataset',dataset,'--policy-dir',policy_dir,
            '--scores',scores_dir,'--calibration',calibration_dir,'--source-root',source_root,'--output',run_root/'artifacts'],'pilot.log')
    except Exception as error:(run_root/'launch-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
(run_root/'pipeline-status.json').write_text(json.dumps(dict(setup_ok=SETUP_OK,returncode=returncode,training_started=False),indent=2)+'\n')
''')
cell('markdown','## Archive before preview\n\nDownload **sg-recover-real-recovery-pilot-report.zip**. It contains available videos, telemetry, events, source, metadata and failures, excluding model weights and package caches. Keep the saved output version.')
base14=json.loads((source/'experiments/4_rewind/notebooks/14_physical_rewind_probe.ipynb').read_text(encoding='utf-8'))
archive=next(''.join(c['source']) for c in base14['cells'] if c['cell_type']=='code' and 'from zipfile' in ''.join(c['source']))
cell('code',archive.replace('sg-recover-physical-rewind-report.zip','sg-recover-real-recovery-pilot-report.zip'))
cell('markdown','## Optional episode table and videos\n\nErrors and incomplete episodes remain visible. Success on two starts is not a statistically established method advantage.')
cell('code',r'''
try:
    from IPython.display import Video
    import pandas as pd
    folder=run_root/'artifacts'
    if (folder/'summary.json').exists():display(json.loads((folder/'summary.json').read_text()))
    if (folder/'episodes.csv').exists():display(pd.read_csv(folder/'episodes.csv'))
    for path in sorted(folder.rglob('*.mp4')):print(path.parent.name);display(Video(str(path),embed=True,width=500))
except Exception as error:print('Optional preview unavailable:',error,'; report ZIP already saved.')
''')
target=root/'experiments/4_rewind/notebooks/15_can_recovery_integration_pilot.ipynb'
target.write_bytes((json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5),indent=1,ensure_ascii=False)+'\n').encode());print(target)
