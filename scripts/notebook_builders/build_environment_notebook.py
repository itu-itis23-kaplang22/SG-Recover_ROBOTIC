"""Build a standalone CPU Dataset and simulator compatibility notebook."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[2]
cells = []


def cell(kind, source):
    item = dict(cell_type=kind, id=f'env-{len(cells):02d}', metadata={}, source=source.strip()+'\n')
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    cells.append(item)


cell('markdown', '''# SG-Recover: Dataset and simulator compatibility check
Use a private CPU notebook with Internet enabled. Attach your saved **SG-Recover Demonstrations** Dataset. Save Version > Save & Run All.

This notebook verifies both mounted files and their trajectory splits, installs an isolated simulator environment, and runs 100 absolute-pose hold steps for Can and Square with two cameras. It does not train a policy or establish compatibility with the legacy training stack. The simulator dependencies are isolated from the notebook's preinstalled training packages. Installation and rendering can fail on a different cloud image; retain the logs for diagnosis.''')
cell('code', r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys

working = Path('/kaggle/working')
if not working.is_dir():
    raise RuntimeError('Run on Kaggle with Internet enabled and your Dataset attached.')
run = working / 'sg-recover-environment' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run.mkdir(parents=True)
candidates = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        continue
    if data.get('kind') == 'selective_official_demonstration_preparation':
        candidates.append((path.parent, data))
if len(candidates) != 1:
    raise RuntimeError(f'Expected exactly one prepared Dataset; found {len(candidates)}. Attach only the intended version.')
dataset, manifest = candidates[0]
if manifest.get('status') != 'prepared':
    raise RuntimeError('Dataset preparation did not pass. Inspect its manifest before proceeding.')
checks = {}
for task in ('can', 'square'):
    record = manifest['tasks'][task]
    path = dataset / task / 'ph' / 'image_abs.hdf5'
    if path.stat().st_size != record['file_bytes']:
        raise ValueError(f'{task}: file size mismatch')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        if stream.read(8) != b'\x89HDF\r\n\x1a\n':
            raise ValueError(f'{task}: invalid HDF5 signature')
        stream.seek(0)
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != record['sha256']:
        raise ValueError(f'{task}: SHA-256 mismatch')
    split = json.loads((dataset / 'splits' / f'{task}.json').read_text())
    fit, validation = set(split['fit']), set(split['validation'])
    if len(fit) != 160 or len(validation) != 40 or fit & validation:
        raise ValueError(f'{task}: invalid or overlapping trajectory split')
    if not record['schema_audit']['passed']:
        raise ValueError(f'{task}: source schema audit did not pass')
    checks[task] = dict(status='passed', sha256=digest.hexdigest(), fit=len(fit), validation=len(validation))
    print(task, checks[task], flush=True)
(run / 'dataset-check.json').write_text(json.dumps(dict(dataset=str(dataset), tasks=checks), indent=2))
print('Dataset checks passed. Source files remain in the read-only input mount.')
''')
cell('markdown', '''## Install the isolated CPU simulator environment
The tested dependency pins below describe the modern simulator smoke environment. This step downloads packages, not demonstrations or GPU training libraries. Logs and resolved versions are retained with the results.''')
pins = (root/'environments/simulator-linux.txt').read_text(encoding='utf-8')
cell('code', 'requirements = '+repr(pins)+r'''

bootstrap = working / 'sg-recover-uv-bootstrap'
setup_environment = dict(os.environ, PYTHONPATH=str(bootstrap),
                         UV_PYTHON_INSTALL_DIR=str(working / 'sg-recover-python'),
                         UV_CACHE_DIR=str(working / '.sg-recover-uv-cache'))
def setup_command(command):
    print('Running:', ' '.join(map(str, command)), flush=True)
    result = subprocess.run(command, env=setup_environment, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    with (run / 'environment-setup.log').open('a') as log:
        log.write(result.stdout + '\n')
    if result.returncode:
        print(result.stdout[-16000:])
        raise RuntimeError('Environment setup failed; retain environment-setup.log.')
    return result.stdout
setup_command([sys.executable, '-m', 'pip', 'install', '--target', str(bootstrap), 'uv==0.9.18'])
uv = [sys.executable, '-m', 'uv']
setup_command([*uv, 'python', 'install', '3.12.3'])
# A new path avoids reusing an incomplete ensurepip environment from an earlier run.
venv = working / ('sg-recover-simulator-py312-' + run.name)
setup_command([*uv, 'venv', '--python', '3.12.3', '--seed', str(venv)])
python = venv / 'bin' / 'python'
actual = subprocess.check_output([str(python), '-c', 'import sys; print(sys.version)'], text=True)
(run / 'simulator-python.txt').write_text(actual)
if not actual.startswith('3.12.3'):
    raise RuntimeError('Unexpected simulator Python version: ' + actual)
(run / 'requirements.txt').write_text(requirements)
with (run / 'installation.log').open('w') as log:
    result = subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(run / 'requirements.txt')], stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    print((run / 'installation.log').read_text()[-12000:])
    raise RuntimeError('Simulator installation failed; retain installation.log.')
resolved = subprocess.check_output([str(python), '-m', 'pip', 'freeze'], text=True)
(run / 'resolved-packages.txt').write_text(resolved)
print('Isolated environment ready:', python)
''')
cell('markdown', '''## Run both real simulator checks
Each task must complete 100 steps, produce nonblank 84×84 camera frames, and hold the end effector within 1 cm. EGL rendering is tested in a separate process so a native renderer crash does not terminate the notebook kernel. A passing pose hold is not manipulation success or evidence of a trained policy.''')
source = (root/'scripts/simulator_smoke.py').read_text(encoding='utf-8')
cell('code', 'simulator_source = '+repr(source)+r'''

script_dir = run / 'scripts'
script_dir.mkdir(exist_ok=True)
script = script_dir / 'simulator_smoke.py'
script.write_text(simulator_source)
environment = dict(os.environ, MUJOCO_GL='egl', PYTHONUNBUFFERED='1')
with (run / 'simulator.log').open('w') as log:
    result = subprocess.run([str(python), str(script), '--output', str(run / 'simulator'), '--steps', '100'], env=environment, stdout=log, stderr=subprocess.STDOUT)
print((run / 'simulator.log').read_text()[-16000:])
summary = dict(kind='cloud_environment_check', simulator_returncode=result.returncode,
               dataset_checks=checks, training_started=False, legacy_training_compatibility_verified=False)
if result.returncode == 0:
    simulator = json.loads((run / 'simulator' / 'manifest.json').read_text())
    summary['simulator_tasks'] = simulator['tasks']
summary['status'] = 'passed' if result.returncode == 0 else 'needs_review'
(run / 'summary.json').write_text(json.dumps(summary, indent=2))
print('FINAL STATUS:', summary['status'])
print('Save this complete output directory:', run)
if result.returncode:
    raise RuntimeError('Simulator check failed. Share simulator.log and summary.json before continuing.')
''')
cell('markdown', '''## Preserve the evidence and stop before training
In the saved output version, confirm `summary.json` says `passed`, both tasks passed, and camera PNGs exist under `simulator/`. Keep the Dataset and notebook private. Download the small `sg-recover-environment` result directory for the repository report; do not download the demonstration files.

Next: verify policy preprocessing/action conversion and legacy compatibility, then prepare a short single-GPU training/resume pilot. Full training is pending those checks. Do not start a long GPU run from this notebook.''')
notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), cells=cells)
(root/'experiments/1_data/notebooks/02_environment_check.ipynb').write_text(json.dumps(notebook, indent=1)+'\n', encoding='utf-8')
