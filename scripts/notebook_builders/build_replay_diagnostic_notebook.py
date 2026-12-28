"""Build a CPU-only interface diagnostic; always archive, never launch training."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root',type=Path,default=root)
args=parser.parse_args();source=args.source_root
environment_nb=json.loads((source/'experiments/1_data/notebooks/02_environment_check.ipynb').read_text(encoding='utf-8'))
setup_source=next(''.join(c['source']) for c in environment_nb['cells'] if c['cell_type']=='code' and 'uv==0.9.18' in ''.join(c['source']))
requirements=setup_source.split('requirements = ',1)[1].split('\n\nbootstrap =',1)[0]
import ast
requirements=ast.literal_eval(requirements)+'h5py==3.12.1\nimageio>=2.31,<3\nimageio-ffmpeg>=0.5,<0.7\nmatplotlib>=3.7,<4\nPyOpenGL>=3.1.7,<4\n'
embedded={'sg_recover/__init__.py':''}
for name in ('training_data','training_records','statistics','policy_pilot','live_rollout'):
    embedded[f'sg_recover/{name}.py']=(source/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
embedded['sg_recover/replay_diagnostics.py']=(root/'src/sg_recover/replay_diagnostics.py').read_text(encoding='utf-8')
embedded['diagnose_can_replay.py']=(root/'scripts/diagnose_can_replay.py').read_text(encoding='utf-8')
revision=subprocess.run(['git','rev-parse','HEAD'],cwd=source,text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
identity=dict(kind='can_replay_runtime_sources',source_commit=revision.stdout.strip() if revision.returncode==0 else None,
    files={name:hashlib.sha256(text.encode()).hexdigest() for name,text in embedded.items()},
    note='Live rollout/named mapping reuse contributor implementation; no training code or policy weights included')
cells=[]


def cell(kind,text):
    value=dict(cell_type=kind,id=f'replay-diagnostic-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Can interface diagnosis, recorded actions only

**Private Kaggle notebook · Accelerator NONE (CPU) · Internet on. Attach only SG-Recover Demonstrations.** You do not need notebook 08, policy weights or a GPU. This is Gonca's simulator/interface task while policy-training work is handled separately.

Use **Save Version → Save & Run All once**. The notebook verifies the prepared Can file/split, creates the original demonstration videos and replays three fit demonstrations in the same modern absolute/world controller used by the current deployment. It compares starts in position/orientation, finger joints and Can free-joint pose, then logs actual grasp contact, finger positions, Can height and tracking.

This is a diagnostic transfer of named robot/gripper/Can joints and velocities. It does not claim exact equivalence with the legacy simulator, restore all scene/controller internals or train any policy. Every outcome is recorded for review; **no result starts training automatically**. Missing state/XML or replay errors produce an inconclusive record and still proceed to archive creation.

The small ZIP includes source/config/versions, telemetry CSV/JSONL, reference/replay videos, side-by-side camera images, charts and English HTML/Markdown reports. Setup failures are retained too. Actual physics/rendering execution of this new integrated CPU workflow remains to be verified on Kaggle.''')
cell('code',r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import traceback

CONFIG=dict(count=3,task='can',training_started=False,policy_loaded=False)
working=Path('/kaggle/working')
if not working.is_dir():raise RuntimeError('Import this notebook into Kaggle with Accelerator NONE and Internet on.')
run_root=working/'sg-recover-can-replay-diagnostic'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
(run_root/'config.json').write_text(json.dumps(CONFIG,indent=2)+'\n')
dataset=None
candidates=[]
for path in Path('/kaggle/input').rglob('manifest.json'):
    try:record=json.loads(path.read_text())
    except (OSError,ValueError):continue
    if record.get('kind')=='selective_official_demonstration_preparation' and record.get('status')=='prepared':
        candidates.append(path.parent)
if len(candidates)==1:dataset=candidates[0]
else:print('Input problem: attach exactly one prepared demonstration Dataset; found',len(candidates),'. A report will still be created.')
print('Dataset:',dataset)
print('Output:',run_root)
print('CPU only; no policy model and no training will be launched.')
''')
cell('markdown', '''## Isolated Python 3.12 simulator setup

Reuse the CPU environment versions from the verified environment-check workflow. Python, uv, environment and caches stay under /tmp; only small logs, source and results are saved in Output. No Torch, diffusion-policy model, learned weights or training packages are installed for this diagnostic. Setup errors are caught so the ZIP cell can still run.''')
setup=r'''
code_root=run_root/'runtime-code'
for name,text in EMBEDDED.items():
    path=code_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
(run_root/'source-manifest.json').write_text(json.dumps(SOURCE_IDENTITY,indent=2)+'\n')
(run_root/'requirements.txt').write_text(REQUIREMENTS)
SETUP_OK=False
temporary=Path('/tmp')/('sg-recover-cpu-replay-'+run_root.name)
bootstrap=temporary/'bootstrap'
setup_environment=dict(os.environ,PYTHONPATH=str(bootstrap),UV_PYTHON_INSTALL_DIR=str(temporary/'python'),
    UV_CACHE_DIR=str(temporary/'uv-cache'),MUJOCO_GL='egl',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
def setup_command(arguments):
    result=subprocess.run(list(map(str,arguments)),env=setup_environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    with (run_root/'setup.log').open('a') as stream:
        stream.write('$ '+' '.join(map(str,arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-12000:]);raise RuntimeError('CPU environment setup failed; setup.log retained')
    return result.stdout
try:
    if dataset is None:raise RuntimeError('Attach exactly one prepared demonstration Dataset before simulator setup')
    setup_command([sys.executable,'-m','pip','install','--target',bootstrap,'uv==0.9.18'])
    uv=[sys.executable,'-m','uv']
    setup_command([*uv,'python','install','3.12.3'])
    venv=temporary/'venv'
    setup_command([*uv,'venv','--python','3.12.3','--seed',venv])
    python=venv/'bin/python'
    setup_command([python,'-m','pip','install','-r',run_root/'requirements.txt'])
    (run_root/'resolved-packages.txt').write_text(setup_command([python,'-m','pip','freeze']))
    environment=dict(setup_environment,PYTHONPATH=str(code_root))
    result=subprocess.run([str(python),'-c','import robosuite, mujoco, h5py; import diagnose_can_replay; print("CPU replay imports passed")'],
        env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (run_root/'import-probe.log').write_text(result.stdout)
    if result.returncode:raise RuntimeError('Import probe failed; retain import-probe.log')
    SETUP_OK=True;print(result.stdout)
except Exception as error:
    (run_root/'setup-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
    print('SETUP FAILED. No replay or training starts; continue to the report ZIP cell.')
'''
cell('code','EMBEDDED = '+repr(embedded)+'\nSOURCE_IDENTITY = '+repr(identity)+'\nREQUIREMENTS = '+repr(requirements)+'\n'+setup)
cell('markdown', '''## Replay three recorded Can demonstrations and log physical behavior

Stored RGB is displayed without a row flip; live OpenGL frames are reversed once. Named qpos/qvel are transferred only after the old XML/state dimensions and required joint names are checked. The old XML is never loaded blindly into the modern backend. End-effector orientation, actual finger joints and Can pose are checked in addition to end-effector position.

The top row of each start comparison is stored RGB; the bottom is the live reset after named-state transfer. Pixel differences are descriptive and have no automatic pass threshold. No learned policy is loaded. A replay failure can reflect mapping, controller hidden state, scene geometry or dynamics; it does not uniquely identify the cause.''')
cell('code',r'''
returncode=None
if SETUP_OK and dataset is not None:
    with (run_root/'replay-process.log').open('w') as log:
        process=subprocess.Popen([str(python),str(code_root/'diagnose_can_replay.py'),'--dataset',str(dataset),
            '--output',str(run_root/'artifacts'),'--count',str(CONFIG['count'])],env=environment,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
        returncode=process.wait()
    print('Replay process return code:',returncode)
else:
    print('Replay skipped because setup or Dataset selection needs attention. Report will still be created.')
summary=run_root/'artifacts/summary.json'
status=dict(kind='can_replay_notebook',setup_ok=SETUP_OK,dataset_selected=dataset is not None,
    replay_returncode=returncode,training_started=False,policy_loaded=False,automatic_training_authorized=False)
if summary.exists():status['diagnostic']=json.loads(summary.read_text())
(run_root/'pipeline-status.json').write_text(json.dumps(status,indent=2)+'\n')
print('No training has started. Inspect the verdict and all three episode records.')
''')
cell('markdown', '''## Create the report ZIP before optional previews

Save this output version and download **sg-recover-can-replay-diagnostic-report.zip**. Share the ZIP for diagnosis. It contains available reference/replay videos, actual step telemetry, source, setup errors if any, images and reports. It contains no learned weights, Dataset copy or temporary environment/cache. Setup failure, missing states, failed alignment and unsuccessful replay still produce a ZIP; do not rerun model training to obtain these records.''')
cell('code',r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import display, FileLink
files=[]
for path in sorted(run_root.rglob('*')):
    if not path.is_file() or path.name=='output-inventory.json' or any(p in ('.cache','__pycache__') for p in path.parts):continue
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    files.append(dict(path=path.relative_to(run_root).as_posix(),bytes=path.stat().st_size,sha256=digest.hexdigest()))
(run_root/'output-inventory.json').write_text(json.dumps(dict(files=files,training_started=False),indent=2)+'\n')
archive=working/'sg-recover-can-replay-diagnostic-report.zip'
with ZipFile(archive,'w',ZIP_DEFLATED) as zipped:
    for row in files:zipped.write(run_root/row['path'],Path(run_root.name)/row['path'])
    zipped.write(run_root/'output-inventory.json',Path(run_root.name)/'output-inventory.json')
os.chdir(working)
print('Report ready:',round(archive.stat().st_size/1e6,2),'MB')
display(FileLink(archive.name))
''')
cell('markdown', '''## Optional tables, figures and reference/replay videos

The archive already exists. An inconclusive outcome is useful evidence about missing/mismatched start information. A successful replay is a simulator-interface control, not a learned-policy success. No outcome authorizes a long training run automatically.''')
cell('code',r'''
try:
    from IPython.display import Image, HTML
    import base64
    import pandas as pd
    folder=run_root/'artifacts'
    if (folder/'summary.json').exists():display(json.loads((folder/'summary.json').read_text()))
    if (folder/'replay-table.csv').exists():display(pd.read_csv(folder/'replay-table.csv'))
    for path in sorted(folder.rglob('*.png')):display(Image(filename=str(path)))
    for path in sorted(folder.rglob('*.mp4')):
        print(path.relative_to(folder))
        encoded=base64.b64encode(path.read_bytes()).decode('ascii')
        display(HTML('<video controls width="600"><source src="data:video/mp4;base64,'+encoded+'" type="video/mp4"></video>'))
except Exception as error:
    print('Optional preview unavailable:',str(error),'; originals remain in the saved report ZIP.')
''')
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
target=root/'experiments/2_can_policy/notebooks/11_can_replay_diagnostic.ipynb'
target.write_bytes((json.dumps(notebook,indent=1,ensure_ascii=False)+'\n').encode('utf-8'))
print(target)
