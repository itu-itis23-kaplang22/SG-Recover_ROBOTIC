"""Build the combined real-data audit, full policy training and reporting notebook."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[2]
upstream = root/'vendor/FAIL-Detect'
revision = 'b758e55f7c0c988188f2e4876ffc03ae8a3c30ed'
pending = ['diffusion_policy.policy.flow_unet_hybrid_image_policy', 'diffusion_policy.model.diffusion.ema_model']
seen = set()
while pending:
    module = pending.pop()
    if module in seen: continue
    seen.add(module)
    path = upstream.joinpath(*module.split('.')).with_suffix('.py')
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('diffusion_policy.'):
            pending.append(node.module)
        if isinstance(node, ast.Import):
            pending.extend(alias.name for alias in node.names if alias.name.startswith('diffusion_policy.'))
paths = [m.replace('.', '/')+'.py' for m in sorted(seen)]
paths += ['LICENSE']+[f'diffusion_policy/configs_robomimic/image_{task}_ph_visual_flow_policy_cnn.yaml' for task in ('can', 'square')]
manifest = dict(repository='https://github.com/CXU-TRI/FAIL-Detect', revision=revision, files={})
for name in paths:
    canonical = subprocess.check_output(['git', 'show', f'{revision}:{name}'], cwd=upstream)
    manifest['files'][name] = hashlib.sha256(canonical).hexdigest()
embedded = {'sg_recover/__init__.py': ''}
for module in ('training_data', 'training_records'):
    embedded[f'sg_recover/{module}.py'] = (root/f'src/sg_recover/{module}.py').read_text(encoding='utf-8')
embedded['train_image_policy.py'] = (root/'scripts/train_image_policy.py').read_text(encoding='utf-8')
cells = []
def cell(kind, source):
    value = dict(cell_type=kind, id=f'training-{len(cells):02d}', metadata={}, source=source.strip()+'\n')
    if kind == 'code': value.update(outputs=[], execution_count=None)
    cells.append(value)

cell('markdown', '''# SG-Recover: Full image-policy training and research records

**Private notebook · GPU enabled · Internet enabled · attach the prepared demonstration Dataset.** Start with **Save Version → Save & Run All** so the training artifacts are retained in a saved output version. This notebook includes notebook 03's input audit; a separate run of 03 is optional.

The intended full upstream two-camera encoder and flow U-Net are instantiated from pinned, SHA-256-checked source files. There is no silent substitution with a small model. A real optimizer/checkpoint-resume pilot must pass before the remaining training updates run. The first GPU attempt reached optimization but failed after reloading normalizer parameters onto CPU. This version explicitly remaps and checks restored policy/EMA devices; its corrected continuation still requires GPU verification. Package/import, CUDA, deterministic-kernel or memory failures stop training and retain logs.

Defaults start **1,000 optimizer updates for Can, then Square**, batch 1 with 8 accumulation steps, AMP and EMA, on GPU 0. This is an initial training stage, not the original 800-epoch benchmark schedule or a claim of a converged robot policy. The second GPU, if present, is unused. Training runs are bounded by a three-hour wall budget plus checkpoint/report finalization.

Outputs include CSV/JSON metrics, PNG/SVG dashboards, a Markdown report, data/camera summaries, fixed-noise held-out validation, one generated held-out action window, and last/best training checkpoints. Offline error is not robot success, recovery improvement or calibration coverage.''')
cell('code', r'''
from pathlib import Path
from datetime import datetime, timezone
from importlib import metadata
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

# Edit only this block before starting a new saved run.
CONFIG = dict(tasks=['can', 'square'], seed=1103, max_steps=1000,
    batch_size=1, accumulation_steps=8, learning_rate=1e-4,
    warmup_steps=100, gradient_clip=1.0, mixed_precision=True, amp_initial_scale=1024.,
    validation_samples=8, validate_every=100, checkpoint_every=250,
    log_every=10, wall_time_seconds=3*60*60)
# To resume, attach the previous saved notebook output and set the path to its
# artifacts directory containing can/last.pt and/or square/last.pt.
# Keep CONFIG and the GPU/runtime identical for a strict continuation.
RESUME_ROOT = None

working = Path('/kaggle/working')
if not working.is_dir(): raise RuntimeError('Run this notebook on Kaggle.')
run_root = working/'sg-recover-training'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
def command(arguments, *, env=None):
    result = subprocess.run(list(map(str, arguments)), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    with (run_root/'bootstrap.log').open('a') as log:
        log.write('$ '+' '.join(map(str, arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-16000:])
        raise RuntimeError('Setup failed; retain bootstrap.log. Training has not started.')
    return result.stdout
probe = command([sys.executable, '-c',
    "import torch, torchvision, json; assert torch.cuda.is_available(), 'Enable a GPU accelerator'; "
    "print(json.dumps({'torch':torch.__version__, 'torchvision':torchvision.__version__, "
    "'gpu':torch.cuda.get_device_name(0), 'gpu_gib':torch.cuda.get_device_properties(0).total_memory/2**30}))"])
print(probe)
candidates = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try: record = json.loads(path.read_text())
    except (OSError, ValueError): continue
    if record.get('kind') == 'selective_official_demonstration_preparation': candidates.append(path.parent)
if len(candidates) != 1: raise RuntimeError(f'Attach exactly one prepared Dataset; found {len(candidates)}.')
dataset = candidates[0]
print('Dataset:', dataset)
print('Output:', run_root)
''')
cell('markdown', '''## Isolate training dependencies and verify the upstream source

An ephemeral virtual environment inherits Kaggle's existing CUDA-enabled Torch/torchvision. Exact constraints protect those packages and the host NumPy/HDF5/SciPy versions from replacement. The simulator environment is not reused. Logs and resolved versions are saved, while the environment/cache stay under `/tmp` and are not part of the notebook output.

Only required upstream files and their original license are downloaded from the pinned revision, then checked against build-time SHA-256 values. No GitHub credentials are needed. If installation or imports fail, inspect `bootstrap.log`; do not start an unrelated long training command.''')
cell('code', 'UPSTREAM_MANIFEST = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+r'''

temporary = Path('/tmp')/('sg-recover-runtime-'+run_root.name)
bootstrap = temporary/'bootstrap'
environment = dict(os.environ, PYTHONPATH=str(bootstrap),
    UV_CACHE_DIR=str(temporary/'uv-cache'), CUBLAS_WORKSPACE_CONFIG=':4096:8',
    MPLBACKEND='Agg', PYTHONUNBUFFERED='1', WANDB_MODE='disabled')
command([sys.executable, '-m', 'pip', 'install', '--target', bootstrap, 'uv==0.9.18'])
uv = [sys.executable, '-m', 'uv']
venv = temporary/'venv'
if not (venv/'pyvenv.cfg').exists():
    command([*uv, 'venv', '--python', sys.executable, '--system-site-packages', '--seed', venv], env=environment)
python = venv/'bin/python'
constraints = run_root/'host-constraints.txt'
protected = ['torch', 'torchvision', 'numpy', 'h5py', 'scipy']
constraints.write_text(''.join(f'{key}=={metadata.version(key)}\n' for key in protected))
requirements = ['robomimic==0.2.0', 'diffusers==0.35.1', 'einops==0.8.1',
                'omegaconf==2.3.0', 'zarr==2.18.7', 'numcodecs==0.15.1',
                'dill==0.3.9', 'matplotlib>=3.7,<4']
(run_root/'requirements.txt').write_text('\n'.join(requirements)+'\n')
# egl_probe 1.0.2 uses an old CMake project. Build it explicitly with CMake 3,
# before robomimic dependency resolution, and expose detailed native-build logs.
command([python, '-m', 'pip', 'install', 'cmake==3.31.6', 'setuptools==80.9.0', 'wheel==0.45.1'], env=environment)
cmake_bin = command([python, '-c', 'import cmake; print(cmake.CMAKE_BIN_DIR)'], env=environment).strip()
environment['PATH'] = cmake_bin+os.pathsep+str(venv/'bin')+os.pathsep+os.environ.get('PATH', '')
print(command(['cmake', '--version'], env=environment))
command([python, '-m', 'pip', 'install', '--no-build-isolation', '--verbose', 'egl_probe==1.0.2'], env=environment)
command([python, '-m', 'pip', 'install', '-c', constraints, *requirements], env=environment)
(run_root/'resolved-packages.txt').write_text(command([python, '-m', 'pip', 'freeze'], env=environment))
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
source_root = run_root/'upstream-source'
for name, expected in UPSTREAM_MANIFEST['files'].items():
    url = f"https://raw.githubusercontent.com/CXU-TRI/FAIL-Detect/{UPSTREAM_MANIFEST['revision']}/{name}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(4*1024*1024+1)
    if len(data) > 4*1024*1024 or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Upstream source integrity mismatch: '+name)
    path = source_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    parent = path.parent
    while parent != source_root:
        if parent.name != 'configs_robomimic': (parent/'__init__.py').touch(exist_ok=True)
        parent = parent.parent
(source_root/'source-manifest.json').write_text(json.dumps(UPSTREAM_MANIFEST, indent=2)+'\n')
(run_root/'config.json').write_text(json.dumps(CONFIG, indent=2)+'\n')
# Explicit PYTHONPATH is inherited by the training subprocess, not by the notebook kernel.
environment['PYTHONPATH'] = str(code_root)+os.pathsep+str(source_root)
print(command([python, '-c',
    'import torch, torchvision; from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy; '
    'from sg_recover.training_data import DemonstrationWindows; print("Training imports passed; CUDA:", torch.cuda.is_available())'], env=environment))
''')
cell('markdown', '''## Audit, verify continuation, and train both tasks

The subprocess streams progress to this cell and `training-process.log`. Before optimization, it performs the combined input audit and checks full Dataset digests. For each task it records a real uninterrupted next optimizer update, reloads a serialized checkpoint and compares the repeated numerical state, including model/EMA, Adam, scaler and RNG. Failure stops the run.

After the pilot, initial-stage training continues automatically. `last.pt` contains complete continuation state; `best.pt` holds the best EMA policy weights for evaluation, keeping output storage smaller. All updates use fit windows sampled with replacement; validation uses a fixed held-out set and fixed random flow noise. A paused status means the configured wall budget was reached and `last.pt` should be used in the next session.''')
cell('code', r'''
arguments = [str(python), str(code_root/'train_image_policy.py'),
    '--config', str(run_root/'config.json'), '--dataset', str(dataset),
    '--output', str(run_root/'artifacts'), '--source-root', str(source_root)]
if RESUME_ROOT is not None:
    arguments.extend(['--resume-root', str(RESUME_ROOT)])
with (run_root/'training-process.log').open('w') as log:
    process = subprocess.Popen(arguments, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True); log.write(line); log.flush()
    returncode = process.wait()
print('Training process return code:', returncode)
if returncode:
    print('Training stopped. Keep the logs and run the report ZIP cell below; do not describe this as successful training.')
''')
cell('markdown', '''## Inspect tables and saved figures

The dashboard displays recorded measurements only. `completed_stage` means the configured initial step budget finished, not that the policy solved the robot tasks. Open-loop curves compare one generated held-out action window with its demonstration, and do not measure closed-loop task success.''')
cell('code', r'''
import pandas as pd
from IPython.display import display, Image
artifacts = run_root/'artifacts'
summary_path = artifacts/'summary.json'
if summary_path.exists(): display(json.loads(summary_path.read_text()))
comparison = artifacts/'task-comparison.csv'
if comparison.exists(): display(pd.read_csv(comparison))
for task in CONFIG['tasks']:
    folder = artifacts/task
    print('\nTASK:', task)
    for name in ('dataset-statistics.csv', 'validation.csv', 'training.csv'):
        path = folder/name
        if path.exists():
            print(name); display(pd.read_csv(path).tail(10))
    for path in sorted((folder/'figures').glob('*.png')):
        display(Image(filename=str(path)))
''')
cell('markdown', '''## Download the small report; preserve large checkpoints in saved outputs

This ZIP excludes `.pt` checkpoint weights and partial files. It contains metrics, plots, source/license records, configuration, logs and checkpoint digests. Download it for the Git repository. Last/best `.pt` files stay in the **saved notebook output version**; confirm their presence and sizes there. A live session alone is not durable storage.

To continue a paused run, attach the previous saved notebook output as an input, use this same notebook/config/runtime/GPU, and set `RESUME_ROOT` to the previous `artifacts` directory. Checkpoint hashes and source/config/data/split/runtime identity must match. The schedule and sampler state are restored; this does not restart from weights alone.

Keep the initial-stage metrics for planning a longer training schedule. Recovery evaluation, logpZO/RND fitting, conformal calibration and robot rollout success are later stages and are not produced by this training notebook.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink
archive = working/'sg-recover-training-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in run_root.rglob('*'):
        if path.is_file() and path.suffix not in ('.pt', '.partial') and '__pycache__' not in path.parts:
            zipped.write(path, Path(run_root.name)/path.relative_to(run_root))
os.chdir(working)
print(f'Report ZIP: {archive.stat().st_size/1e6:.2f} MB; checkpoint weights remain in saved outputs.')
display(FileLink(archive.name))
''')
notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
    kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')))
(root/'experiments/2_can_policy/notebooks/04_train_image_policy.ipynb').write_text(json.dumps(notebook, indent=1)+'\n', encoding='utf-8')
(root/'environments/training-upstream-source.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
