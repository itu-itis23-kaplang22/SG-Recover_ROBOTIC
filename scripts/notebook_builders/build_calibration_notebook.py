"""Build notebook 13: action-ranking check, Can calibration rollouts and the alarm band."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]


def code_cell(notebook, marker):
    cells = json.loads(next(root.glob(f'experiments/*/notebooks/{notebook}')).read_text(encoding='utf-8'))['cells']
    return next(''.join(c['source']) for c in cells if c['cell_type'] == 'code' and marker in ''.join(c['source']))


# Same installed environment as the training notebook, whose live tests this must match.
setup = code_cell('10_train_can_fast.ipynb', 'UPSTREAM_MANIFEST =')
bootstrap = setup[setup.index('\ntemporary =')+1:setup.index('\ncode_root =')].replace('sg-recover-fast-runtime-', 'sg-recover-calibration-runtime-')
# Same pinned source, copied from an attached output and checked file by file.
scoring = code_cell('09_fit_score_models.ipynb', 'EXPECTED_SOURCE =')
source_copy = scoring[scoring.index('sources = [p.parent'):scoring.index("(run_root/'config.json')")]
embedded = {'sg_recover/__init__.py': ''}
for name in ('training_data', 'training_records', 'statistics', 'policy_pilot', 'pilot_reports', 'fast_policy', 'live_rollout', 'demo_look', 'scores', 'calibration', 'ranking'):
    embedded[f'sg_recover/{name}.py'] = (root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('evaluate_policy_pilot', 'live_evaluator', 'train_score_models', 'check_action_ranking', 'collect_calibration'):
    embedded[name+'.py'] = (root/f'scripts/{name}.py').read_text(encoding='utf-8')
manifest = json.loads((root/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
cells = []


def cell(kind, text):
    value = dict(cell_type=kind, id=f'calibration-{len(cells):02d}', metadata={}, source=text.strip()+'\n')
    if kind == 'code': value.update(execution_count=None, outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Check the action score and calibrate the Can alarm

**Private notebook · GPU T4 x2 · Internet on.** Attach (1) the prepared **SG-Recover Demonstrations** Dataset, (2) the saved output of **SG-10** version 3 (Can policy, step 10,300) and (3) the saved output of **SG-09** version 1 (logpZO and RND). Policy and scores are picked by SHA-256; any others are ignored.

Use **Save Version → Save & Run All** once. The notebook:

1. **Checks RND's ranking** on held-out demonstrations: for the same observation, does it prefer the demonstrated chunk to wrong ones, and does its favourite of eight policy samples lie closer to the demonstration than a random one?
2. **Runs the unmodified policy** on new starts (seeds from 20000) until 200 runs succeed, recording logpZO at every replan. It stops after at most 320 starts or 6 hours.
3. **Fits the alarm band** (alpha 0.05): the first 100 successes set its shape, the next 100 its width.

No recovery or disturbance runs here. The two steps are independent, so a problem in one does not stop the other.''')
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

POLICY_SHA256 = '2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd'  # SG-10 best.pt, step 10,300
SCORES_SHA256 = '25aa9df3f3070187b6bf09ce6a448f8f2fe0cad6f20a2f925a65c67e26802b30'  # SG-09 score-models.pt
CONFIG = dict()  # Settings: DEFAULT_CONFIG in collect_calibration.py
working = Path('/kaggle/working')
if not working.is_dir(): raise RuntimeError('Run this notebook on Kaggle.')
run_root = working/'sg-recover-calibration'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
def command(arguments, *, env=None):
    result = subprocess.run(list(map(str, arguments)), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with (run_root/'bootstrap.log').open('a') as file:
        file.write('$ '+' '.join(map(str, arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-18000:])
        raise RuntimeError('Setup failed; retain bootstrap.log. Nothing has been collected.')
    return result.stdout
datasets = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try: data = json.loads(path.read_text())
    except (OSError, ValueError): continue
    if data.get('kind')=='selective_official_demonstration_preparation' and data.get('status')=='prepared':
        datasets.append(path.parent)
if len(datasets)!=1: raise RuntimeError(f'Attach exactly one prepared Dataset; found {len(datasets)}.')
dataset = datasets[0]
policies = [p.parent for p in sorted(Path('/kaggle/input').rglob('can/best.pt')) if (p.parent/'checkpoints.json').is_file()
            and json.loads((p.parent/'checkpoints.json').read_text())['best']['sha256']==POLICY_SHA256]
if not policies: raise RuntimeError('The step-10,300 policy is not attached: add the SG-10 output.')
policy_dir = policies[0]
fitted = [p.parent for p in sorted(Path('/kaggle/input').rglob('can/score-models.pt')) if (p.parent/'summary.json').is_file()
          and json.loads((p.parent/'summary.json').read_text()).get('score_models_sha256')==SCORES_SHA256]
if not fitted: raise RuntimeError('The fitted scores are not attached: add the SG-09 output.')
scores_dir = fitted[0]
print('Dataset:', dataset); print('Policy:', policy_dir); print('Scores:', scores_dir); print('Output:', run_root)
gpus = int(command([sys.executable, '-c', 'import torch; print(torch.cuda.device_count())']).strip().splitlines()[-1])  # torch.cuda
if gpus < 1: raise RuntimeError('Enable the GPU T4 x2 accelerator.')  # torch.cuda
''')
cell('markdown', '''## Set up

Installs the same pinned packages as the training notebook in a separate environment, and checks every file of the pinned FAIL-Detect source.''')
cell('code', 'EXPECTED_SOURCE = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\n\n'+bootstrap+r'''
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
'''+source_copy+r'''
environment.update(PYTHONPATH=str(code_root)+os.pathsep+str(source_root), MUJOCO_GL='egl')
def stream(arguments, log):
    """Run a long step, showing and saving its output."""
    with (run_root/log).open('w') as file:
        process = subprocess.Popen(list(map(str, arguments)), env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            file.write(line); file.flush()
            if 'robosuite' not in line: print(line, end='', flush=True)
        return process.wait()
inputs = ['--policy-dir', policy_dir, '--scores', scores_dir, '--source-root', source_root]
print(command([python, '-c', 'import torch, robosuite, mujoco, h5py, collect_calibration, check_action_ranking, live_evaluator; from sg_recover.scores import build_scores; print("Imports passed", torch.cuda.device_count(), "GPU(s)")'], env=environment)[-300:])
''')
cell('markdown', '''## Check RND's ranking

The two verdicts were fixed before this run (decision 0006). They say what to expect from ranking; they do not change the method. Being close to one demonstration is only a proxy for a good action.''')
cell('code', r'''
ranking_code = stream([python, code_root/'check_action_ranking.py', *inputs, '--output', run_root/'ranking'], 'ranking.log')
print('Ranking check return code:', ranking_code)
''')
cell('markdown', '''## Collect rollouts and fit the band

A progress line appears about every ten finished starts.''')
cell('code', r'''
(run_root/'calibration-config.json').write_text(json.dumps(CONFIG, indent=2)+'\n')
collection_code = stream([python, code_root/'collect_calibration.py', '--dataset', dataset, *inputs, '--output', run_root/'calibration',
                          '--config', run_root/'calibration-config.json', '--devices', ','.join(f'cuda:{i}' for i in range(gpus))], 'calibration.log')
print('Calibration return code:', collection_code)
''')
cell('markdown', '''## Save the report

The ZIP holds everything needed later, including `calibration/band.npz` and the per-episode scores. Videos cover the first five starts and every failed run.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import display, FileLink, Image
shutil.rmtree(run_root/'calibration/claims', ignore_errors=True)
archive = working/'sg-recover-calibration-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in sorted(run_root.rglob('*')):
        if (path.is_file() and path.suffix not in ('.pt', '.partial')
                and not any(part in ('__pycache__', 'upstream-source', 'runtime-code') for part in path.parts)):
            zipped.write(path, Path(run_root.name)/path.relative_to(run_root))
os.chdir(working)
print(f'Report: {archive.stat().st_size/1e6:.1f} MB'); display(FileLink(archive.name))
if (run_root/'calibration/band.png').exists(): display(Image(filename=str(run_root/'calibration/band.png')))
if ranking_code or collection_code: raise RuntimeError('One step failed; the report above still has its logs.')
''')
notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python', version='3'), accelerator='GPU'), nbformat=4, nbformat_minor=5)
target = root/'experiments/3_scores/notebooks/13_calibrate_can_alarm.ipynb'
target.write_bytes((json.dumps(notebook, indent=1, ensure_ascii=False)+'\n').encode('utf-8'))
print(target)
