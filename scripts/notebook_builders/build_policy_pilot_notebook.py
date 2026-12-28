"""Build one notebook for saved-weight verification and closed-loop baseline pilots."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
training = json.loads((root/'experiments/2_can_policy/notebooks/04_train_image_policy.ipynb').read_text(encoding='utf-8'))
bootstrap_cell = next(c['source'] for c in training['cells'] if c['cell_type']=='code' and 'UPSTREAM_MANIFEST =' in c['source'])
bootstrap = bootstrap_cell[bootstrap_cell.index('\ntemporary =')+1:bootstrap_cell.index('\ncode_root =')]
requirements_node = next(n for n in ast.parse(bootstrap).body if isinstance(n, ast.Assign)
    and isinstance(n.targets[0], ast.Name) and n.targets[0].id=='requirements')
requirements = ast.literal_eval(requirements_node.value)+[
    'robosuite==1.5.1', 'mujoco==3.3.7', 'numba==0.61.2',
    'imageio>=2.31,<3', 'imageio-ffmpeg>=0.5,<0.7', 'PyOpenGL>=3.1.7,<4']
begin = bootstrap.index('requirements =')
end = bootstrap.index("(run_root/'requirements.txt')", begin)
bootstrap = bootstrap[:begin]+'requirements = '+repr(requirements)+'\n'+bootstrap[end:]
bootstrap = bootstrap.replace('sg-recover-runtime-', 'sg-recover-pilot-runtime-')
bootstrap = bootstrap.replace("'pip', 'freeze'", "'pip', 'freeze', '--local'")
manifest = json.loads((root/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
embedded = {'sg_recover/__init__.py': ''}
for name in ('training_data', 'training_records', 'statistics', 'policy_pilot', 'pilot_reports'):
    embedded[f'sg_recover/{name}.py'] = (root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('evaluate_policy_pilot', 'simulator_smoke'):
    embedded[name+'.py'] = (root/f'scripts/{name}.py').read_text(encoding='utf-8')
cells = []
def cell(kind, source):
    value = dict(cell_type=kind, id=f'pilot-{len(cells):02d}', metadata={}, source=source.strip()+'\n')
    if kind=='code': value.update(execution_count=None, outputs=[])
    cells.append(value)

cell('markdown', '''# SG-Recover: Saved-policy verification and closed-loop pilot

Use a **private GPU notebook with Internet enabled**. Attach **two inputs**: (1) the prepared Can/Square demonstration Dataset, and (2) the **saved output version of the completed training notebook**, including actual `artifacts/can/best.pt` and `artifacts/square/best.pt`. A small report ZIP or the exported training notebook does not contain the weights.

Run using **Save Version → Save & Run All once**. This starts a separate saved run; do not also run a duplicate interactive training/pilot session. The notebook does not retrain or write model weights. Checkpoints are read directly from the read-only input mount, avoiding large output copies.

This is a six-episode diagnostic pilot: three fixed seeds per task, at most 400 control steps per episode, with the frozen best EMA policy and no recovery. It checks artifacts, controller/rendering, live observations and full 16-step predictions, executing indices [1:9] before replanning. The modern scene is not yet proven equivalent to the legacy benchmark. A `completed_pilot` status means the planned episodes ran, not that the robot succeeded.''')
cell('code', r'''
from pathlib import Path
from datetime import datetime, timezone
from importlib import metadata
import hashlib
import json
import os
import shutil
import subprocess
import sys

CONFIG = dict(tasks=['can', 'square'], seeds=[21001, 21002, 21003], max_steps=400, mixed_precision=True)
# Normally auto-discovered. Set this only if multiple completed versions are attached.
TRAINING_ARTIFACTS = None
working = Path('/kaggle/working')
if not working.is_dir(): raise RuntimeError('Run this notebook on Kaggle.')
run_root = working/'sg-recover-policy-pilot'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
def command(arguments, *, env=None):
    result = subprocess.run(list(map(str, arguments)), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with (run_root/'bootstrap.log').open('a') as file:
        file.write('$ '+' '.join(map(str, arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-18000:])
        raise RuntimeError('Setup failed; retain bootstrap.log. No policy pilot has completed.')
    return result.stdout
print(command([sys.executable, '-c', 'import torch, torchvision; assert torch.cuda.is_available(), "Enable a GPU accelerator"; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))']))
datasets = []; models = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try: data = json.loads(path.read_text())
    except (OSError, ValueError): continue
    if data.get('kind')=='selective_official_demonstration_preparation' and data.get('status')=='prepared':
        datasets.append(path.parent)
for path in Path('/kaggle/input').rglob('summary.json'):
    try: data = json.loads(path.read_text())
    except (OSError, ValueError): continue
    if data.get('status')=='completed_stage' and all((path.parent/task/'best.pt').is_file() for task in ('can','square')):
        models.append(path.parent)
if len(datasets)!=1: raise RuntimeError(f'Attach exactly one prepared Dataset; found {len(datasets)}.')
if TRAINING_ARTIFACTS is None:
    if len(models)!=1:
        raise RuntimeError(f'Found {len(models)} completed outputs with actual weights. Attach the saved training NOTEBOOK OUTPUT version containing both best.pt files, then rerun.')
    artifacts = models[0]
else:
    artifacts = Path(TRAINING_ARTIFACTS)
dataset = datasets[0]
print('Dataset:', dataset)
print('Training artifacts:', artifacts)
print('Pilot output:', run_root)
''')
cell('markdown', '''## Recreate the training imports and modern simulator in one isolated runtime

The environment inherits Kaggle's CUDA Torch pair and protects its NumPy/HDF5/SciPy versions. CMake 3 builds the known legacy egl_probe dependency. Modern robosuite/MuJoCo are added without copying weights. This GPU/NumPy/simulator combination has not yet executed in this project; the subsequent pose-hold preflight is a required compatibility gate.

Logs include installation output, host constraints and locally installed package versions; they are not a complete inventory of unrelated preinstalled host packages. Source files are copied from the attached saved run only after checking the pinned hashes and original manifest.''')
setup = 'EXPECTED_SOURCE = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\n\n'+bootstrap+r'''
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
training_source = artifacts.parent/'upstream-source'
actual_manifest = json.loads((training_source/'source-manifest.json').read_text())
if actual_manifest != EXPECTED_SOURCE: raise ValueError('Training upstream source differs from the pinned pilot source.')
source_root = run_root/'upstream-source'
for name, digest in EXPECTED_SOURCE['files'].items():
    data = (training_source/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest: raise ValueError('Source hash mismatch: '+name)
    path = source_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    parent = path.parent
    while parent != source_root:
        if parent.name != 'configs_robomimic': (parent/'__init__.py').touch(exist_ok=True)
        parent = parent.parent
shutil.copyfile(training_source/'source-manifest.json', source_root/'source-manifest.json')
(run_root/'config.json').write_text(json.dumps(CONFIG, indent=2)+'\n')
environment.update(PYTHONPATH=str(code_root)+os.pathsep+str(source_root), MUJOCO_GL='egl')
print(command([python, '-c', 'import torch, robosuite, mujoco; from sg_recover.policy_pilot import ObservationHistory; print("Pilot imports passed; CUDA:",torch.cuda.is_available())'], env=environment))
'''
cell('code', setup)
cell('markdown', '''## Controller/rendering preflight and frozen-policy episodes

The first subprocess checks 20 absolute-pose hold steps in each task without a learned policy. This tests the combined runtime's cameras, controller and rendering; it is recorded separately from policy success. If it passes, actual best checkpoint digests, source/data/split identities and model placement are checked before six closed-loop policy episodes.

Both observation frames are refreshed from the physical stream. Initial history repeats the reset observation. Raw renderer images are explicitly OpenGL-oriented; the observation adapter flips their rows once to match stored robomimic OpenCV-oriented RGB before CHW conversion. HDF5 images are already oriented and are not flipped. Body-frame quaternion observations are retained, while the controller acts on the grip site in absolute world coordinates. Predicted actions are not silently clipped or replaced with a scripted grasp. Source metadata, image conventions and modern controller settings are recorded. An error stops the pilot instead of silently fabricating failure counts.''')
cell('code', r'''
def live_process(arguments, log_name):
    with (run_root/log_name).open('w') as file:
        process = subprocess.Popen(list(map(str, arguments)), env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True); file.write(line); file.flush()
        return process.wait()
preflight = live_process([python, code_root/'simulator_smoke.py', '--output', run_root/'simulator-preflight', '--steps', '20'], 'simulator-preflight.log')
if preflight == 0:
    returncode = live_process([python, code_root/'evaluate_policy_pilot.py',
        '--config', run_root/'config.json', '--dataset', dataset, '--artifacts', artifacts,
        '--source-root', source_root, '--output', run_root/'artifacts'], 'pilot-process.log')
    print('Pilot process return code:', returncode)
else:
    returncode = preflight
    print('Simulator preflight failed. Pilot was not started; retain its log and run the report ZIP cell below.')
if returncode: print('Inspect failure logs before interpreting success rates. The report ZIP cell remains available.')
''')
cell('markdown', '''## Inspect measured outcomes, images and sample videos

Errors, incomplete episodes and planned episodes are kept distinct. Three seeds per task are too few for a reliable success estimate or for comparing recovery methods. A completed pilot with zero successes is still a valid diagnostic outcome that calls for policy/interface analysis; training loss alone cannot resolve it.

Check the first task's camera reference against live images, final object placement and video. Source/modern scene equivalence is not established by matching image shapes or by a successful pose-hold check.''')
cell('code', r'''
from IPython.display import display, Image, HTML
import base64
import pandas as pd
folder = run_root/'artifacts'
if (folder/'summary.json').exists(): display(json.loads((folder/'summary.json').read_text()))
for name in ('episodes.csv','task-summary.csv'):
    if (folder/name).exists(): display(pd.read_csv(folder/name))
if (folder/'pilot-dashboard.png').exists(): display(Image(filename=str(folder/'pilot-dashboard.png')))
for path in sorted(folder.glob('*-training-camera-reference.png')): display(Image(filename=str(path)))
for path in sorted(folder.glob('*/*-final.png')): display(Image(filename=str(path)))
for path in sorted(folder.glob('*/rollout.mp4')):
    try:
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        display(HTML('<video controls width="600"><source src="data:video/mp4;base64,'+encoded+'" type="video/mp4"></video>'))
    except Exception as error:
        print('Video preview unavailable:', path.name, str(error), '; the original MP4 remains in the report ZIP.')
''')
cell('markdown', '''## Download the small pilot report

The ZIP includes per-step actions/states, complete predicted chunks, success/termination records, timing, renderer/controller/runtime identities, plots, images and two sample videos. It excludes compilation caches and contains no model weights. Original trained weights stay in the saved training output version. Do not rerun training to obtain these artifacts.

Save the pilot output version. `completed_pilot` means all six planned episodes completed; inspect their actual success values separately. Next steps depend on the observed failures/successes: verify interfaces/scene matching and policy quality before committing compute to longer training, frozen score-model fitting or the recovery experiments.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink
archive = working/'sg-recover-policy-pilot-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in run_root.rglob('*'):
        if path.is_file() and not any(part in ('.cache','__pycache__') for part in path.parts):
            zipped.write(path, Path(run_root.name)/path.relative_to(run_root))
os.chdir(working)
print(f'Pilot report: {archive.stat().st_size/1e6:.2f} MB; no model weights copied.')
display(FileLink(archive.name))
''')
# Create the durable report ZIP before optional UI displays. A display failure
# must not prevent archiving already completed episodes and logs.
cells = cells[:6]+cells[8:10]+cells[6:8]
notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
    kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')))
(root/'experiments/2_can_policy/notebooks/05_policy_rollout_pilot.ipynb').write_text(json.dumps(notebook, indent=1)+'\n', encoding='utf-8')

# A bounded follow-up for the confirmed Can-complete / Square-unstarted run.
square = json.loads(json.dumps(notebook))
square['cells'][0]['source'] = square['cells'][0]['source'].replace(
    '# SG-Recover: Saved-policy verification and closed-loop pilot',
    '# SG-Recover: Square-only follow-up pilot').replace(
    'This is a six-episode diagnostic pilot: three fixed seeds per task,',
    'This follow-up runs three Square episodes only; the confirmed Can 0/3 measurements are retained separately. It uses')
for item in square['cells']:
    if item['cell_type']=='code':
        item['source'] = item['source'].replace("tasks=['can', 'square']", "tasks=['square']")
    else:
        item['source'] = item['source'].replace('before six closed-loop policy episodes', 'before the selected closed-loop policy episodes').replace(
            'all six planned episodes', 'all selected planned episodes')
(root/'experiments/6_square/notebooks/05_square_only_pilot.ipynb').write_text(json.dumps(square, indent=1)+'\n', encoding='utf-8')

alignment = json.loads(json.dumps(notebook))
alignment['cells'][0]['source'] = '''# SG-Recover: Camera-alignment correction pilot

Use a private GPU notebook with Internet enabled. Attach the same prepared Dataset and completed SG-04 training output containing both actual best.pt files. Start Save Version / Save & Run All once; do not launch a duplicate interactive run.

The earlier deployment fed raw OpenGL camera rows to a policy trained on already row-flipped robomimic images. This adapter now performs exactly one raw OpenGL -> stored OpenCV row conversion, while keeping model weights, normalization, action representation, inference step count and control budget unchanged. The renderer convention is explicitly pinned and recorded.

This short comparison runs **one episode per task, seed 21001, max 400 control steps**. It does not retrain or fit recovery scores. Compare against the same seed's recorded old-interface outcome. One trial per task is an interface diagnostic, not a reliable estimate or proof that the orientation defect caused all failures. Other legacy/modern scene differences remain unresolved.

Inspect initial/source camera frames, final states, actions and videos. The report ZIP is created before optional preview. No model weights are copied to the output.
'''
for item in alignment['cells']:
    if item['cell_type']=='code':
        item['source'] = item['source'].replace('seeds=[21001, 21002, 21003]', 'seeds=[21001]')
        item['source'] = item['source'].replace("working/'sg-recover-policy-pilot'", "working/'sg-recover-camera-alignment'")
        item['source'] = item['source'].replace("working/'sg-recover-policy-pilot-report.zip'", "working/'sg-recover-camera-alignment-report.zip'")
    else:
        item['source'] = item['source'].replace('before six closed-loop policy episodes', 'before two closed-loop policy episodes').replace(
            'Three seeds per task are too few', 'One seed per task is too little').replace(
            'all six planned episodes', 'both planned episodes')
(root/'experiments/2_can_policy/notebooks/06_camera_alignment_pilot.ipynb').write_text(json.dumps(alignment, indent=1)+'\n', encoding='utf-8')
