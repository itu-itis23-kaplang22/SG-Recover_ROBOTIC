"""Build one Kaggle notebook for Can continuation, paired evaluation and durable evidence."""
import ast
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
training=json.loads((root/'experiments/2_can_policy/notebooks/04_train_image_policy.ipynb').read_text(encoding='utf-8'))
setup=next(c['source'] for c in training['cells'] if c['cell_type']=='code' and 'UPSTREAM_MANIFEST =' in c['source'])
bootstrap=setup[setup.index('\ntemporary =')+1:setup.index('\ncode_root =')]
bootstrap=bootstrap.replace('sg-recover-runtime-','sg-recover-extension-runtime-').replace("'pip', 'freeze'","'pip', 'freeze', '--local'")
requirements_node=next(n for n in ast.parse(bootstrap).body if isinstance(n,ast.Assign)
    and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='requirements')
requirements=ast.literal_eval(requirements_node.value)+['robosuite==1.5.1','mujoco==3.3.7','numba==0.61.2',
    'imageio>=2.31,<3','imageio-ffmpeg>=0.5,<0.7','PyOpenGL>=3.1.7,<4']
a=bootstrap.index('requirements =');b=bootstrap.index("(run_root/'requirements.txt')",a)
bootstrap=bootstrap[:a]+'requirements = '+repr(requirements)+'\n'+bootstrap[b:]
diagnostic=json.loads((root/'experiments/2_can_policy/notebooks/07_recorded_policy_diagnostic.ipynb').read_text(encoding='utf-8'))
initial=next(c['source'] for c in diagnostic['cells'] if c['cell_type']=='code')
old="CONFIG = dict(tasks=['can', 'square'], validation_windows=4, fit_windows=2, prediction_seeds=[31001, 31002], mixed_precision=True)"
assert old in initial
initial=initial.replace(old,"CONFIG = dict(additional_steps=2500, learning_rate=3e-5, warmup_steps=100,\n    flow_validation_windows=16, validate_every=500, checkpoint_every=250, training_wall_seconds=2*60*60,\n    prediction_seeds=[31001, 31002], live_seeds=[21001, 21002, 21003])")
initial=initial.replace("working/'sg-recover-camera-alignment'","working/'sg-recover-can-extension'")
initial=initial.replace("working/'sg-recover-policy-diagnostic'","working/'sg-recover-can-extension'")
initial=initial.replace('Diagnostic output:','Experiment output:').replace('No diagnostic has completed.','No experiment has completed.')
initial=initial.replace('TRAINING_ARTIFACTS = None','TRAINING_ARTIFACTS = None\n# Optional: attach an earlier notebook 08 output to resume its stage under identical settings.\nRESUME_STAGE_ROOT = None')
initial+=r'''
parent_records = json.loads((artifacts/'can/checkpoints.json').read_text())
if not (artifacts/'can/last.pt').is_file():
    raise RuntimeError('Attach the original training output containing actual can/last.pt, not a report ZIP.')
expected_parent = parent_records['last']['identity']
print(command([sys.executable, '-c',
    "import torch; assert torch.cuda.device_count()=="+str(expected_parent['device_count'])+
    ", 'Choose the original GPU T4 x2 accelerator for exact RNG-state restoration'; print('GPU count matches parent')"]))
print('Additional updates:', CONFIG['additional_steps'], '; parent:', parent_records['last']['step'])
print('Preserve full saved output for weights. Download the small report ZIP separately.')
'''
embedded={'sg_recover/__init__.py':''}
for name in ('training_data','training_records','statistics','policy_pilot','pilot_reports','policy_diagnostics','extension_records'):
    embedded[f'sg_recover/{name}.py']=(root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('train_image_policy','continue_can_policy','evaluate_policy_pilot','diagnose_saved_policy',
             'measure_can_checkpoint','simulator_smoke','run_can_extension_pipeline'):
    embedded[name+'.py']=(root/f'scripts/{name}.py').read_text(encoding='utf-8')
manifest=json.loads((root/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
cells=[]


def cell(kind,text):
    value=dict(cell_type=kind,id=f'extension-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Can continuation, paired comparisons and complete records

**Private Kaggle notebook · GPU T4 x2 · Internet on.** Only GPU 0 optimizes, but the original checkpoint contains RNG states for two devices, so use the same accelerator configuration. Attach exactly (1) the prepared **SG-Recover Demonstrations** Dataset and (2) the completed **SG-04_MODEL_TRAIN output version**, containing actual `can/last.pt`, both best checkpoints and original source/metadata. A report ZIP is insufficient.

Import this notebook, then choose **Save Version → Save & Run All once**. Do not also run an interactive duplicate. The original saved inputs are read-only and remain the control; only Can is continued. This is a measured intervention, not a guarantee of task success.

The notebook performs a short simulator preflight, measures the original model on recorded windows, restores full Can policy/EMA/Adam/scaler/RNG state, verifies actual serialized continuation and executes **up to 2,500 additional updates**, with a two-hour optimization/validation/checkpoint wall cap. Source checking, setup and comparisons are additional. It then measures selected best EMA weights on the same recorded windows/noise and runs **three matched 400-step live seeds for each policy**, recording all six videos. Total runtime can exceed two hours.

A new stage-local schedule warms up for 100 updates to 3e-5, then decays. This explicit schedule extension preserves optimizer moments and global update numbering; it does not silently bypass the original strict identity check. A 16-trajectory validation panel selects best weights. Live outcomes never select the checkpoint. If the stage-start model remains best, the output says so.

All source/configs, lineage, continuation checks, sampled windows, update metrics, generated plans, per-step robot records, images, videos, PNG/SVG charts, CSV/JSON and English HTML/Markdown reports are saved. New **last.pt** and **best.pt** remain in the full saved output. The small report ZIP deliberately excludes weight bytes and caches. Keep both the full saved version and the ZIP.''')
cell('code',initial)
cell('markdown', '''## Verify source and prepare the combined runtime

The isolated runtime inherits the host CUDA Torch pair and protects its NumPy/HDF5/SciPy versions. It reuses the successful CMake 3 dependency workaround. Pinned upstream files and the original license are copied from the attached training output after SHA-256 verification. The continued trainer additionally requires exact parent runtime/source/data/config/normalizer identities before updates.

This new integrated GPU experiment has not yet executed. Local tests cover the stage clock, pairing, single-task checkpoint handling, report export and archive exclusion rules. Setup/import failures stop here with bootstrap.log; experiment-phase failures are handled below with partial evidence and a report ZIP.''')
cell('code','EXPECTED_SOURCE = '+repr(manifest)+'\nEMBEDDED = '+repr(embedded)+'\n\n'+bootstrap+r'''
code_root = run_root/'runtime-code'
for name, text in EMBEDDED.items():
    path = code_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
training_source = artifacts.parent/'upstream-source'
actual_manifest = json.loads((training_source/'source-manifest.json').read_text())
if actual_manifest != EXPECTED_SOURCE: raise ValueError('Attached source differs from the pinned parent source.')
source_root = run_root/'upstream-source'
for name, digest in EXPECTED_SOURCE['files'].items():
    data = (training_source/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest: raise ValueError('Upstream source hash mismatch: '+name)
    path = source_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    parent = path.parent
    while parent != source_root:
        if parent.name != 'configs_robomimic': (parent/'__init__.py').touch(exist_ok=True)
        parent = parent.parent
shutil.copyfile(training_source/'source-manifest.json', source_root/'source-manifest.json')
(run_root/'config.json').write_text(json.dumps(CONFIG, indent=2)+'\n')
environment.update(PYTHONPATH=str(code_root)+os.pathsep+str(source_root),MUJOCO_GL='egl')
print(command([python, '-c', 'import torch, robosuite, mujoco; from continue_can_policy import ExtensionTrainer; from sg_recover.extension_records import render_extension_report; print("Extension imports passed", torch.cuda.get_device_name(0))'], env=environment))
''')
cell('markdown', '''## Run the complete experiment

Phases are logged separately: preflight → original recorded panel → continued training → selected-checkpoint recorded panel → original live trials → selected-checkpoint live trials. The original and new live trials both occur after optimization so training can start promptly. Both use identical declared seeds and the same corrected camera/controller code.

The recorded panel retains the six Can windows from notebook 07 and adds distinct validation trajectory/phase windows before any updates. Both stochastic predictions are retained; no demonstration-based oracle selection is used. These are development diagnostics, not a pristine final test set.

Checkpoint selection uses a declared broader fixed flow panel. Weights save every 250 additional updates; validation/checkpoint selection occurs every 500. Training CSV/JSONL and sampled-window rows are preserved. A serialization test compares an identical next optimizer update and exact state/RNG digests before the long run. A wall-capped stage is labeled paused and its verified best still receives comparisons. Do not interpret a completed pipeline or low offline loss as robot success.''')
cell('code',r'''
archive = working/'sg-recover-can-extension-report.zip'
arguments = [python, code_root/'run_can_extension_pipeline.py', '--run-root', run_root,
    '--dataset', dataset, '--artifacts', artifacts, '--source-root', source_root,
    '--config', run_root/'config.json', '--archive', archive]
if RESUME_STAGE_ROOT is not None: arguments.extend(['--resume-stage-root', Path(RESUME_STAGE_ROOT)])
with (run_root/'pipeline-process.log').open('w') as log:
    process = subprocess.Popen(list(map(str,arguments)),env=environment,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in process.stdout:
        print(line,end='',flush=True);log.write(line);log.flush()
    returncode=process.wait()
print('Pipeline process return code:',returncode)
if returncode:print('One or more phases failed. Retain the partial report and saved output; do not restart original training.')
''')
cell('markdown', '''## Preserve outputs and download the report before previews

Check **pipeline-status.json** and **artifacts/summary.json**. A normal full stage has 2,500 additional updates and global step 3,500. The selected best step can be earlier. A wall-capped run is explicitly marked `completed_with_paused_training`; failure records identify the failed phase.

Keep the full saved Output: `artifacts/can/last.pt`, `best.pt`, `checkpoints.json`, stage/source metadata and all experiment records. These are required for future continuation/evaluation. Download **sg-recover-can-extension-report.zip** for review/Git; it includes all small records, figures and six episode videos when all phases complete. Weights are excluded from this small ZIP to avoid another multi-gigabyte download. Input weights are never copied into it.

The pipeline refreshes its small report at phase boundaries. This cell rebuilds the archive using only the standard library as a final fallback before optional preview. A hard session/host failure can still interrupt work; periodic checkpoints reduce lost completed updates but cannot guarantee preservation outside the saved output version.''')
cell('code',r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import display, FileLink
small_files=[];weight_files=[]
for path in sorted(run_root.rglob('*')):
    if not path.is_file() or path.name=='output-inventory.json':continue
    if any(part in ('.cache','__pycache__') for part in path.parts):continue
    relative=path.relative_to(run_root).as_posix()
    if path.suffix in ('.pt','.partial'):
        weight_files.append(dict(path=relative,bytes=path.stat().st_size,in_small_zip=False));continue
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    small_files.append(dict(path=relative,bytes=path.stat().st_size,sha256=digest.hexdigest()))
# The outer process log is complete now; refresh its final digest before ZIP.
(run_root/'output-inventory.json').write_text(json.dumps(dict(small_files=small_files,weight_files=weight_files,
    weight_digest_source='artifacts/can/checkpoints.json; preserve full saved output',original_training_weights_copied=False),indent=2)+'\n')
with ZipFile(archive,'w',ZIP_DEFLATED) as zipped:
    for record in small_files:
        zipped.write(run_root/record['path'],Path(run_root.name)/record['path'])
    zipped.write(run_root/'output-inventory.json',Path(run_root.name)/'output-inventory.json')
os.chdir(working)
print(f'Small report: {archive.stat().st_size/1e6:.2f} MB')
print('Preserve full saved output for weights:',run_root/'artifacts/can')
if (run_root/'pipeline-status.json').exists():display(json.loads((run_root/'pipeline-status.json').read_text()))
display(FileLink(archive.name))
''')
cell('markdown', '''## Optional comparison tables, learning curves, all figures and all trial videos

The durable report has already been created. Position/rotation error and command-sign metrics are separate from measured task success. Read per-seed results and actual checkpoint selection step. Three seeds per policy support a small descriptive comparison, not a reliable benchmark claim. The report also retains historical/additional cohort metrics and raw paired action changes.

If inline display fails, original files and the standalone report.html remain in the ZIP. Nothing in this preview changes weights or executes extra robot steps.''')
cell('code',r'''
from IPython.display import Image, HTML
import base64
import pandas as pd
try:
    for name in ('offline-comparison.csv','paired-live-outcomes.csv','live-comparison.csv'):
        if (run_root/name).exists():display(pd.read_csv(run_root/name))
    for path in sorted((run_root/'comparison-figures').glob('*.png')):display(Image(filename=str(path)))
    for path in sorted((run_root/'offline').glob('*/figures/*.png')):display(Image(filename=str(path)))
    for path in sorted((run_root/'live').glob('*/*/rollout.mp4')):
        print('Trial video:',path.relative_to(run_root))
        encoded=base64.b64encode(path.read_bytes()).decode('ascii')
        display(HTML('<video controls width="600"><source src="data:video/mp4;base64,'+encoded+'" type="video/mp4"></video>'))
except Exception as error:
    print('Optional preview unavailable:',str(error),'; all existing original files remain in the report ZIP.')
''')
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3'),accelerator='GPU'),nbformat=4,nbformat_minor=5)
target=root/'experiments/2_can_policy/notebooks/08_can_continue_compare.ipynb'
target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
print(target)
