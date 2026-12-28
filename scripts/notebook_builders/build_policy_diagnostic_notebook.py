"""Build the bounded recorded-observation diagnostic from the verified training bootstrap."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
training = json.loads((root/'experiments/2_can_policy/notebooks/04_train_image_policy.ipynb').read_text(encoding='utf-8'))
training_setup = next(c['source'] for c in training['cells'] if c['cell_type']=='code' and 'UPSTREAM_MANIFEST =' in c['source'])
bootstrap = training_setup[training_setup.index('\ntemporary =')+1:training_setup.index('\ncode_root =')]
bootstrap = bootstrap.replace('sg-recover-runtime-', 'sg-recover-diagnostic-runtime-')
bootstrap = bootstrap.replace("'pip', 'freeze'", "'pip', 'freeze', '--local'")
pilot = json.loads((root/'experiments/2_can_policy/notebooks/06_camera_alignment_pilot.ipynb').read_text(encoding='utf-8'))
initial = next(c['source'] for c in pilot['cells'] if c['cell_type']=='code')
old = "CONFIG = dict(tasks=['can', 'square'], seeds=[21001], max_steps=400, mixed_precision=True)"
assert old in initial
initial = initial.replace(old, "CONFIG = dict(tasks=['can', 'square'], validation_windows=4, fit_windows=2, prediction_seeds=[31001, 31002], mixed_precision=True)")
initial = initial.replace('sg-recover-policy-pilot', 'sg-recover-policy-diagnostic')
initial = initial.replace('Pilot output:', 'Diagnostic output:').replace('No policy pilot has completed.', 'No diagnostic has completed.')
embedded = {'sg_recover/__init__.py': ''}
for name in ('training_data', 'training_records', 'statistics', 'policy_pilot', 'pilot_reports', 'policy_diagnostics'):
    embedded[f'sg_recover/{name}.py'] = (root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('evaluate_policy_pilot', 'diagnose_saved_policy'):
    embedded[name+'.py'] = (root/f'scripts/{name}.py').read_text(encoding='utf-8')
manifest = json.loads((root/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
cells = []


def cell(kind, text):
    value = dict(cell_type=kind, id=f'diagnostic-{len(cells):02d}', metadata={}, source=text.strip()+'\n')
    if kind == 'code': value.update(execution_count=None, outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Diagnose frozen predictions on recorded demonstrations

**Private notebook · GPU enabled · Internet enabled.** Attach (1) the prepared demonstration Dataset and (2) the saved output of **SG-04_MODEL_TRAIN**, containing the actual best.pt files, normalizers, checkpoint metadata and upstream-source directory. Keep exactly one completed training output attached. The camera-pilot report ZIP is not a model input.

Import this notebook and choose **Save Version → Save & Run All once**. Do not also start an interactive Run All. This performs **24 frozen predictions total**: two stochastic samples on four distinct validation trajectories and two distinct fit trajectories per task. It uses recorded observations, without training, a simulator or recovery. It compares physical position/orientation/gripper errors and simple diagnostic references. Original weights are read in place and never copied to outputs.

The preceding corrected-input pilot failed both tasks. These measurements help decide whether to investigate learning/inference or the live scene/control interface. They do not automatically fix the policy or measure manipulation success. Small tables, PNG/SVG figures, complete predictions, selected windows and an English report are archived before optional previews.''')
cell('code', initial)
cell('markdown', '''## Reuse the training import environment and verified source

The isolated environment inherits Kaggle's CUDA Torch/torchvision and protects host NumPy/HDF5/SciPy. It uses the same CMake 3 workaround as training. It does not install or launch the modern simulator. Pinned upstream sources and their original license are copied from the attached training output only after verifying every file hash. Loading both checkpoints, source/data/split and fit-normalizer identities is checked before predictions.''')
cell('code', 'EXPECTED_SOURCE = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\n\n'+bootstrap+r'''
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
training_source = artifacts.parent/'upstream-source'
actual_manifest = json.loads((training_source/'source-manifest.json').read_text())
if actual_manifest != EXPECTED_SOURCE: raise ValueError('Attached upstream source differs from the pinned training source.')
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
print(command([python, '-c', 'import torch; from diagnose_saved_policy import main; assert torch.cuda.is_available(); print("Diagnostic imports passed:", torch.cuda.get_device_name(0))'], env=environment))
''')
cell('markdown', '''## Predict on actual recorded observations

No extra row flip is applied to stored HDF5 images. Checkpoint normalizers are compared with the original fit-only records. The complete original 16-step sampler is used, with executed offsets 1–8 marked separately. Predictions and windows are written incrementally.

Reference methods are a fit-only mean action (SO(3) rotation mean) and repeating the previous demonstrated target. The latter is an offline diagnostic control, not a deployable policy using only the model's observations. Both stochastic model samples are retained without oracle selection. Neutral gripper targets are excluded from sign agreement and counted separately through the total/non-neutral counts. Positive/negative sign labels denote the command, not verified contact.

After 24 predictions expect `completed_diagnostic`. A failure preserves a partial summary and process log; the next cell still creates the report ZIP. GPU execution of this new notebook is not yet verified.''')
cell('code', r'''
with (run_root/'diagnostic-process.log').open('w') as log:
    process = subprocess.Popen(list(map(str, [python, code_root/'diagnose_saved_policy.py',
        '--config', run_root/'config.json', '--dataset', dataset, '--artifacts', artifacts,
        '--source-root', source_root, '--output', run_root/'artifacts'])),
        env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True); log.write(line); log.flush()
    returncode = process.wait()
print('Diagnostic process return code:', returncode)
if returncode: print('Diagnostic failed or is partial. Retain the report below; do not interpret it as a completed experiment.')
''')
cell('markdown', '''## Preserve and download the small report

The ZIP contains predictions, per-offset and aggregated CSVs, a standalone HTML report with figures, Markdown, runtime and source identities. It excludes environments/caches and never includes model weights. Save this completed output version, then download **sg-recover-policy-diagnostic-report.zip** from its Output section. Share that ZIP to select the next intervention. A setup failure before this cell requires retaining bootstrap.log instead.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import display, FileLink
archive = working/'sg-recover-policy-diagnostic-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in run_root.rglob('*'):
        if path.is_file() and not any(part in ('.cache','__pycache__') for part in path.parts):
            zipped.write(path, Path(run_root.name)/path.relative_to(run_root))
os.chdir(working)
print(f'Report ready: {archive.stat().st_size/1e6:.2f} MB; original weights remain in saved training outputs.')
display(FileLink(archive.name))
''')
cell('markdown', '''## Optional tables and figures

This preview follows archive creation. All graphs and the complete report remain in the ZIP if inline display fails. Low action error is not a task-success guarantee. Use fit/validation differences and component errors alongside the existing live action records to decide between implementation checks, scene/control diagnosis and a measured training continuation.''')
cell('code', r'''
from IPython.display import Image
import pandas as pd
folder = run_root/'artifacts'
try:
    if (folder/'summary.json').exists(): display(json.loads((folder/'summary.json').read_text()))
    if (folder/'metrics.csv').exists():
        metrics = pd.read_csv(folder/'metrics.csv')
        display(metrics[metrics['offsets']=='executed'])
    for path in sorted((folder/'figures').glob('*.png')): display(Image(filename=str(path)))
except Exception as error:
    print('Optional preview unavailable:', str(error), '; use the saved report ZIP.')
''')
notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python', version='3'), accelerator='GPU'), nbformat=4, nbformat_minor=5)
target = root/'experiments/2_can_policy/notebooks/07_recorded_policy_diagnostic.ipynb'
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
print(target)
