"""Build notebook 10: fast Can training with live tests (reuses the verified training bootstrap)."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
training = json.loads((root/'experiments/2_can_policy/notebooks/04_train_image_policy.ipynb').read_text(encoding='utf-8'))
setup = next(c['source'] for c in training['cells'] if c['cell_type'] == 'code' and 'UPSTREAM_MANIFEST =' in c['source'])
bootstrap = setup[setup.index('\ntemporary =')+1:setup.index('\ncode_root =')]
bootstrap = bootstrap.replace('sg-recover-runtime-', 'sg-recover-fast-runtime-').replace("'pip', 'freeze'", "'pip', 'freeze', '--local'")
node = next(n for n in ast.parse(bootstrap).body if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'requirements')
requirements = ast.literal_eval(node.value)+['robosuite==1.5.1', 'mujoco==3.3.7', 'numba==0.61.2',
    'imageio>=2.31,<3', 'imageio-ffmpeg>=0.5,<0.7', 'PyOpenGL>=3.1.7,<4']
start = bootstrap.index('requirements ='); end = bootstrap.index("(run_root/'requirements.txt')", start)
bootstrap = bootstrap[:start]+'requirements = '+repr(requirements)+'\n'+bootstrap[end:]
embedded = {'sg_recover/__init__.py': ''}
for name in ('training_data', 'training_records', 'statistics', 'policy_pilot', 'pilot_reports', 'fast_policy', 'live_rollout', 'demo_look'):
    embedded[f'sg_recover/{name}.py'] = (root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('evaluate_policy_pilot', 'live_evaluator', 'replay_demonstrations', 'train_can_fast', 'smoke_report'):
    embedded[name+'.py'] = (root/f'scripts/{name}.py').read_text(encoding='utf-8')
manifest = json.loads((root/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
cells = []


def cell(kind, text):
    value = dict(cell_type=kind, id=f'fast-{len(cells):02d}', metadata={}, source=text.strip()+'\n')
    if kind == 'code': value.update(execution_count=None, outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Train Can until it works, with live tests along the way

**Private notebook · GPU T4 x2 · Internet on.** Attach (1) the prepared **SG-Recover Demonstrations** Dataset and (2) the **saved output of notebook 08**, which holds the step-3,500 weights (`artifacts/can/best.pt`). A report ZIP has no weights and will not work.

Use **Save Version → Save & Run All** once. The notebook:

1. **Checks the simulator** by replaying ten recorded human demonstrations. Training runs only if this check passes. If it fails **or is inconclusive**, training is skipped and a report is still saved.
2. **Runs a smoke test or trains.** `SMOKE_TEST = True` (the default) takes roughly half an hour: a few minutes of training, a checkpoint save, a reload that continues from it, and a few live tests. Set it to `False` for the long run only after the smoke test passes.
3. **Trains on GPU 0** from the step-3,500 weights with the official batch size (64) and learning rate (1e-4). All images stay in GPU memory.
4. **Tests on GPU 1 at the same time**: ten live episodes per snapshot. The weights with the most successes are kept, and training stops early at 9/10.
5. **Confirms** the chosen weights on twenty fresh starts, and tests the starting weights on the same ones for comparison. **Quote this number**, not the selection score, which is optimistic because it picked the winner.

Training takes at most `train_hours` (8 by default), plus setup, the simulator check and final tests. This fits a 12-hour session but uses a large part of the weekly GPU quota. Training speed on a T4 has not been measured yet; it is printed after every pass over the data.

**To train longer**, attach this notebook's saved output next to the Dataset and run it again. It continues from its own `last.pt`.''')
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

SMOKE_TEST = True  # Set to False for the long run, only after the smoke test has passed.
CONFIG = dict(train_hours=8.0)  # Other settings: DEFAULT_CONFIG in train_can_fast.py
REPLAY_DEMONSTRATIONS = 10
# Normally auto-discovered: the attached Can weights with the highest training step.
PARENT = None
working = Path('/kaggle/working')
if not working.is_dir(): raise RuntimeError('Run this notebook on Kaggle.')
run_root = working/'sg-recover-fast-can'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
def command(arguments, *, env=None):
    result = subprocess.run(list(map(str, arguments)), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with (run_root/'bootstrap.log').open('a') as file:
        file.write('$ '+' '.join(map(str, arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-18000:])
        raise RuntimeError('Setup failed; retain bootstrap.log. No training has started.')
    return result.stdout
gpus = int(command([sys.executable, '-c', 'import torch; print(torch.cuda.device_count())']).strip().splitlines()[-1])
if gpus < 1: raise RuntimeError('Enable the GPU T4 x2 accelerator.')
if gpus == 1:
    print('Only one GPU: live tests will share it and slow training down. GPU T4 x2 is recommended.')
    CONFIG['workers'] = 1
datasets = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try: data = json.loads(path.read_text())
    except (OSError, ValueError): continue
    if data.get('kind')=='selective_official_demonstration_preparation' and data.get('status')=='prepared':
        datasets.append(path.parent)
if len(datasets)!=1: raise RuntimeError(f'Attach exactly one prepared Dataset; found {len(datasets)}.')
dataset = datasets[0]
if PARENT is None:
    found = []
    for path in Path('/kaggle/input').rglob('can/best.pt'):
        if (path.parent/'checkpoints.json').is_file():
            records = json.loads((path.parent/'checkpoints.json').read_text())
            found.append((max(r['step'] for r in records.values()), str(path.parent)))
    if not found: raise RuntimeError('No Can weights found. Attach the full saved output of notebook 08, not its report ZIP.')
    for step, path in sorted(found): print('Found Can weights: step', step, path)
    starting_weights = Path(max(found)[1])
else:
    starting_weights = Path(PARENT)
if shutil.disk_usage(working).free < 14*1024**3: raise RuntimeError('At least 14 GB of free output space is needed.')
print('Dataset:', dataset); print('Starting weights:', starting_weights); print('Output:', run_root)
''')
cell('markdown', '''## Set up training and simulator

Installs the same pinned packages as notebook 08 in a separate environment, and downloads the pinned FAIL-Detect files with hash checks.''')
download = setup[setup.index("source_root = run_root/'upstream-source'"):setup.index("(run_root/'config.json')")]
cell('code', 'UPSTREAM_MANIFEST = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\nimport urllib.request\n\n'+bootstrap+r'''
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
'''+download+r'''
environment.update(PYTHONPATH=str(code_root)+os.pathsep+str(source_root), MUJOCO_GL='egl')
def stream(arguments, log):
    """Run a long step, showing and saving its output."""
    with (run_root/log).open('w') as file:
        process = subprocess.Popen(list(map(str, arguments)), env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            file.write(line); file.flush()
            if 'robosuite' not in line: print(line, end='', flush=True)
        return process.wait()
print(command([python, '-c', 'import torch, robosuite, mujoco, train_can_fast; from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy; print("Imports passed", torch.cuda.device_count(), "GPU(s)")'], env=environment)[-300:])
''')
cell('markdown', '''## Check the simulator with recorded human demonstrations

The demonstrations came from an older simulator version. Each replay sets the recorded start, then repeats the recorded robot commands without any policy. Some misses are normal, since small differences add up without feedback.

- `simulator_usable`: at least one valid replay succeeded.
- `simulator_mismatch`: replays start correctly but none succeeds.
- `inconclusive`: the Dataset does not hold the recorded simulator states, the starts did not match, or the check crashed.

Only `simulator_usable` allows the long run. The other two skip training, and the report is still saved. The smoke test always runs its technical checks, but it cannot pass without `simulator_usable`.''')
cell('code', r'''
code = stream([python, code_root/'replay_demonstrations.py', '--dataset', dataset, '--output', run_root/'replay',
               '--count', REPLAY_DEMONSTRATIONS], 'replay.log')
replay_summary = run_root/'replay/summary.json'
verdict = json.loads(replay_summary.read_text())['verdict'] if not code and replay_summary.is_file() else 'inconclusive'
gate = dict(kind='replay_gate', verdict=verdict, replay_return_code=code, smoke_test=SMOKE_TEST,
            long_training_allowed=verdict=='simulator_usable')
(run_root/'replay-gate.json').write_text(json.dumps(gate, indent=2)+'\n')
print(gate)
''')
cell('markdown', '''## Smoke test, or train and test

Each `epoch` line is one pass over the training data; each `LIVE` line is one snapshot's ten episodes. The learning rate falls smoothly to zero at the end of the time budget, so the last snapshots are usually the best.''')
cell('code', r'''
def train(start, output, config, name):
    path = run_root/f'{name}-config.json'; path.write_text(json.dumps(config, indent=2)+'\n')
    code = stream([python, code_root/'train_can_fast.py', '--dataset', dataset, '--parent', start, '--source-root', source_root,
                   '--output', output, '--config', path, '--scratch', temporary/('snapshots-'+name),
                   '--device', 'cuda:0', '--evaluation-device', 'cuda:1' if gpus > 1 else 'cuda:0'], name+'.log')
    print(name, 'return code:', code); return code
if SMOKE_TEST:
    short = dict(CONFIG, train_hours=.1, resume_checkpoint_minutes=3, selection_seeds=[10000, 10001], confirmation_seeds=[11000, 11001])
    if not train(starting_weights, run_root/'first', short, 'first'):
        train(run_root/'first/can', run_root/'resumed', dict(short, train_hours=.03), 'resumed')
    memory = command([python, '-c', 'import torch; print(torch.cuda.get_device_properties(0).total_memory/2**30)'], env=environment).strip().splitlines()[-1]
    print(command([python, code_root/'smoke_report.py', '--root', run_root, '--gpu-gib', memory, '--planned-hours', CONFIG['train_hours']], env=environment))
    # Smoke weights are throwaway; keeping them could get them picked up as a starting point.
    for path in [*(run_root/'first').rglob('*.pt'), *(run_root/'resumed').rglob('*.pt')]: path.unlink()
elif gate['long_training_allowed']:
    train(starting_weights, run_root/'artifacts', CONFIG, 'training')
else:
    print('TRAINING SKIPPED: the simulator check ended as', verdict)
''')
cell('markdown', '''## Save the report

The small ZIP has the logs, tables, chart and videos for Git, but **no weights**. Keep this notebook's full saved output: `artifacts/can/best.pt` is the chosen policy for notebook 09, and `last.pt` lets training continue.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import display, FileLink, Image, Video
archive = working/'sg-recover-fast-can-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in sorted(run_root.rglob('*')):
        if path.is_file() and path.suffix not in ('.pt', '.partial') and '__pycache__' not in path.parts:
            zipped.write(path, Path(run_root.name)/path.relative_to(run_root))
os.chdir(working)
print(f'Report: {archive.stat().st_size/1e6:.1f} MB'); display(FileLink(archive.name))
print('Simulator check:', gate)
result = run_root/('smoke.json' if SMOKE_TEST else 'artifacts/summary.json')
summary = json.loads(result.read_text()) if result.is_file() else dict(status='no training output; see the logs')
if SMOKE_TEST: print('SMOKE TEST PASSED' if summary.get('passed') else 'SMOKE TEST NOT PASSED', summary.get('checks'))
else: print('Status:', summary['status'], '| stopped because:', summary.get('stop_reason'), '| chosen:', summary.get('selected'))
if not SMOKE_TEST: print('CONFIRMATION ON FRESH STARTS:', summary.get('confirmation'), '| starting weights on the same starts:', summary.get('baseline'))
if (run_root/'artifacts/can/progress.png').exists(): display(Image(filename=str(run_root/'artifacts/can/progress.png')))
for path in sorted((run_root/'artifacts/can/live/confirmation').glob('*.mp4'))[:4]:
    print(path.name); display(Video(str(path), embed=True, width=500))
''')
notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python', version='3'), accelerator='GPU'), nbformat=4, nbformat_minor=5)
target = root/'experiments/2_can_policy/notebooks/10_train_can_fast.ipynb'
target.write_bytes((json.dumps(notebook, indent=1, ensure_ascii=False)+'\n').encode('utf-8'))
print(target)
