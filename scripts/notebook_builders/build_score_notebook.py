"""Build notebook 09: fit logpZO/RND scores on frozen policies (reuses the verified training bootstrap)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
training = json.loads((root/'experiments/2_can_policy/notebooks/04_train_image_policy.ipynb').read_text(encoding='utf-8'))
training_setup = next(c['source'] for c in training['cells'] if c['cell_type']=='code' and 'UPSTREAM_MANIFEST =' in c['source'])
bootstrap = training_setup[training_setup.index('\ntemporary =')+1:training_setup.index('\ncode_root =')]
bootstrap = bootstrap.replace('sg-recover-runtime-', 'sg-recover-score-runtime-')
bootstrap = bootstrap.replace("'pip', 'freeze'", "'pip', 'freeze', '--local'")
embedded = {'sg_recover/__init__.py': ''}
for name in ('training_data', 'training_records', 'fast_policy', 'scores'):
    embedded[f'sg_recover/{name}.py'] = (root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('train_score_models',):
    embedded[name+'.py'] = (root/f'scripts/{name}.py').read_text(encoding='utf-8')
manifest = json.loads((root/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
cells = []


def cell(kind, text):
    value = dict(cell_type=kind, id=f'scores-{len(cells):02d}', metadata={}, source=text.strip()+'\n')
    if kind == 'code': value.update(execution_count=None, outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Fit logpZO and RND scores on the frozen policies

**Private notebook · GPU T4 x2 · Internet enabled.** Attach (1) the prepared demonstration Dataset and (2) the saved notebook output(s) holding the **final** frozen policy for each task. For Can this is the saved output of notebook 10 (Kaggle SG-10, version 3): step 10,300, 17 of 20 fresh live starts. Square has no working policy yet, so `TASKS` contains only Can. `FROZEN_POLICIES` names each final policy by its SHA-256, and other attached weights are ignored. Score models are valid only for the exact policy checkpoint they were fitted on: the saved bundle records its SHA-256 and refuses any other.

Use **Save Version → Save & Run All** once. For each task this:

1. verifies the policy checkpoint, Dataset file, split and pinned source hashes;
2. encodes every fit and validation demonstration window with the frozen policy encoder (fp32, eval mode);
3. records the settings the policy was tested with (20 sampler steps, demonstrations' look), so later code samples candidate actions the same way;
4. trains logpZO (observation score) and RND (observation-action score) on **fit windows only**, with the upstream FAIL-Detect architecture and settings (Adam 1e-4, batch 128, 200 epochs; fp16 autocast for speed);
5. records fit/validation losses per epoch, held-out score distributions and two structure-breaking sanity controls.

With two GPUs the tasks run at the same time, one per GPU. Expected time is roughly 1–2 hours per task, but this has not been measured on a GPU. No simulator, calibration or recovery runs here, and no failure-detection accuracy is measured.''')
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
import threading

CONFIG = dict(epochs=200, batch_size=128, learning_rate=1e-4, seed=1103,
              mixed_precision=True, feature_batch_size=64, workers=2)
TASKS = ['can']  # Add 'square' once its policy is final.
# SHA-256 of each task's final best.pt. The matching folder is found among the attached outputs.
FROZEN_POLICIES = dict(can='2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd')
working = Path('/kaggle/working')
if not working.is_dir(): raise RuntimeError('Run this notebook on Kaggle.')
run_root = working/'sg-recover-score-models'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
def command(arguments, *, env=None):
    result = subprocess.run(list(map(str, arguments)), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with (run_root/'bootstrap.log').open('a') as file:
        file.write('$ '+' '.join(map(str, arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-18000:])
        raise RuntimeError('Setup failed; retain bootstrap.log. No score model has been fitted.')
    return result.stdout
print(command([sys.executable, '-c', 'import torch, torchvision; assert torch.cuda.is_available(), "Enable a GPU accelerator"; print(torch.__version__, torchvision.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))']))
datasets = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try: data = json.loads(path.read_text())
    except (OSError, ValueError): continue
    if data.get('kind')=='selective_official_demonstration_preparation' and data.get('status')=='prepared':
        datasets.append(path.parent)
if len(datasets)!=1: raise RuntimeError(f'Attach exactly one prepared Dataset; found {len(datasets)}.')
dataset = datasets[0]
policy_dirs = {}
for task in TASKS:
    if task not in FROZEN_POLICIES: raise RuntimeError(f'{task}: add its final best.pt SHA-256 to FROZEN_POLICIES.')
    found = {}
    for weights in sorted(Path('/kaggle/input').rglob(f'{task}/best.pt')):
        if (weights.parent/'checkpoints.json').is_file():
            found[weights.parent] = json.loads((weights.parent/'checkpoints.json').read_text())['best']['sha256']
    matching = [folder for folder, digest in found.items() if digest == FROZEN_POLICIES[task]]
    if not matching:
        raise RuntimeError(f'{task}: the final policy {FROZEN_POLICIES[task][:12]} is not attached. Found: ' + str({str(k): v[:12] for k, v in found.items()}))
    policy_dirs[task] = matching[0]
print('Dataset:', dataset)
for task, path in policy_dirs.items(): print(f'{task} policy:', path)
print('Score output:', run_root)
''')
cell('markdown', '''## Reuse the training import environment and verified source

Same isolated environment as policy training (host CUDA Torch, protected NumPy/HDF5/SciPy, CMake 3 workaround), so the policy encoder runs exactly as trained. The pinned upstream source is taken from any attached output whose `source-manifest.json` matches the training pin, and every file hash is checked. The score networks reuse its `ConditionalUnet1D`.''')
cell('code', 'EXPECTED_SOURCE = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\n\n'+bootstrap+r'''
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
sources = [p.parent for p in Path('/kaggle/input').rglob('upstream-source/source-manifest.json')
           if json.loads(p.read_text())==EXPECTED_SOURCE]
if not sources: raise ValueError('Attach a training output containing the pinned upstream-source directory.')
training_source = sources[0]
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
environment.update(PYTHONPATH=str(code_root)+os.pathsep+str(source_root))
print(command([python, '-c', 'import torch; from train_score_models import main; from sg_recover.scores import build_scores; assert torch.cuda.is_available(); print("Score imports passed:", torch.cuda.device_count(), "GPU(s)")'], env=environment))
''')
cell('markdown', '''## Fit the scores

Each task runs in its own process. With two GPUs they run concurrently (`CUDA_VISIBLE_DEVICES` 0 and 1); with one GPU they run one after the other. Output lines are prefixed by task and saved in per-task logs. A failure in one task leaves the other running and keeps its partial `summary.json` and `training.csv`.

Reading the results:
- **validation vs fit** AUROC near 0.5 means held-out demonstrations score like training ones (little overfitting). Values near 1 mean the scores memorised the fit windows, so they would alarm on normal behaviour.
- **sanity controls** (shuffled features for logpZO, mismatched observation/action pairs for RND) should reach AUROC near 1. Low values mean the score ignores the structure it should model.''')
cell('code', r'''
import torch
gpus = torch.cuda.device_count()
def launch(task, gpu):
    env = dict(environment, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen(list(map(str, [python, code_root/'train_score_models.py', '--task', task,
        '--dataset', dataset, '--policy-dir', policy_dirs[task], '--source-root', source_root,
        '--config', run_root/'config.json', '--output', run_root/'artifacts'])),
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
def follow(task, process):
    with (run_root/f'{task}-process.log').open('w') as log:
        for line in process.stdout:
            print(f'[{task}] '+line, end='', flush=True); log.write(line); log.flush()
returncodes = {}
batches = [TASKS] if gpus >= 2 else [[task] for task in TASKS]
for batch in batches:
    running = {task: launch(task, gpu) for gpu, task in enumerate(batch)}
    threads = [threading.Thread(target=follow, args=item) for item in running.items()]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    returncodes.update({task: process.wait() for task, process in running.items()})
print('Return codes:', returncodes)
if any(returncodes.values()): print('At least one task failed or is partial. Keep the report below; do not use its scores.')
''')
cell('markdown', '''## Preserve and download the small report

The ZIP contains configs, runtime and identity records, per-epoch losses, score summaries, sanity AUROCs, figures and logs. It excludes `score-models.pt` (~800 MB per task) and `features.pt`. Those stay in this saved output version, which later calibration and recovery notebooks attach. Save the completed version, then download **sg-recover-score-report.zip** and share it.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import display, FileLink
archive = working/'sg-recover-score-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in run_root.rglob('*'):
        if (path.is_file() and path.name not in ('score-models.pt', 'features.pt')
                and not any(part in ('.cache', '__pycache__', 'upstream-source', 'runtime-code') for part in path.parts)):
            zipped.write(path, Path(run_root.name)/path.relative_to(run_root))
os.chdir(working)
print(f'Report ready: {archive.stat().st_size/1e6:.2f} MB; score weights remain in this saved output.')
display(FileLink(archive.name))
''')
cell('markdown', '''## Optional summaries and figures

Shown after the archive is written. The ZIP still has everything if this display fails.''')
cell('code', r'''
from IPython.display import Image
for task in TASKS:
    folder = run_root/'artifacts'/task
    try:
        summary = json.loads((folder/'summary.json').read_text())
        display({k: summary.get(k) for k in ('task', 'status', 'policy_step', 'policy_settings', 'windows', 'auroc', 'logpzo_seconds', 'rnd_seconds', 'error')})
        for path in sorted((folder/'figures').glob('*.png')): display(Image(filename=str(path)))
    except Exception as error:
        print(task, 'preview unavailable:', error)
''')
notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python', version='3'), accelerator='GPU'), nbformat=4, nbformat_minor=5)
target = root/'experiments/3_scores/notebooks/09_fit_score_models.ipynb'
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
print(target)
