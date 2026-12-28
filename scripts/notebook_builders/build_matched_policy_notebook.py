"""Build notebook 12: one archived frozen-policy comparison, no training."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, default=root)
source = parser.parse_args().source_root
base = json.loads((source/'experiments/2_can_policy/notebooks/11_can_replay_diagnostic.ipynb').read_text(encoding='utf-8'))
base_codes = [''.join(c['source']) for c in base['cells'] if c['cell_type'] == 'code']
requirements = next(ast.literal_eval(node.value) for code in base_codes for node in ast.parse(code).body
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'REQUIREMENTS')
requirements += ('robomimic==0.2.0\ndiffusers==0.35.1\neinops==0.8.1\nomegaconf==2.3.0\n'
                 'zarr==2.18.7\nnumcodecs==0.15.1\ndill==0.3.9\ntorch==2.6.0\ntorchvision==0.21.0\n')
embedded = {'sg_recover/__init__.py': ''}
for name in ('training_data', 'training_records', 'statistics', 'policy_pilot', 'live_rollout', 'fast_policy', 'replay_diagnostics'):
    embedded[f'sg_recover/{name}.py'] = (source/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
embedded['sg_recover/matched_policy.py'] = (root/'src/sg_recover/matched_policy.py').read_text(encoding='utf-8')
embedded['diagnose_can_replay.py'] = (source/'scripts/diagnose_can_replay.py').read_text(encoding='utf-8')
embedded['compare_can_policy.py'] = (root/'scripts/compare_can_policy.py').read_text(encoding='utf-8')
manifest = json.loads((source/'environments/training-upstream-source.json').read_text(encoding='utf-8'))
revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=source, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
identity = dict(kind='frozen_can_comparison_runtime_sources', dependency_base_commit=revision.stdout.strip() if revision.returncode == 0 else None,
                files={name: hashlib.sha256(text.encode()).hexdigest() for name, text in embedded.items()})
cells = []


def cell(kind, text):
    value = dict(cell_type=kind, id=f'matched-policy-{len(cells):02d}', metadata={}, source=text.strip()+'\n')
    if kind == 'code': value.update(execution_count=None, outputs=[])
    cells.append(value)


cell('markdown', '''# SG-Recover: Frozen Can model versus three successful human controls

**Private Kaggle notebook · GPU T4 x2 (one GPU is used) · Internet on.** Attach (1) **SG-Recover Demonstrations**, and (2) **the full saved output of notebook 08**, containing the verified step-3,500 `artifacts/can/best.pt` and `checkpoints.json`. The small report ZIP contains no weights and is insufficient. No new training or optimizer is started. This is Gonca's diagnostic task; Büşra owns Can training separately.

Use **Save Version → Save & Run All once**. Keep the default config. The notebook:

1. Verifies the exact Dataset/split, upstream source and known step-3,500 checkpoint.
2. Repeats successful human-command controls on `demo_176`, `demo_152`, `demo_35` with the same named qpos/qvel mapping as notebook 11.
3. Compares stored inputs, live RGB with stored robot observations, and fully live matched inputs on recorded frames 0/40/80. Paired conditions share noise seeds. A 20-versus-100-step sampler comparison is offline only.
4. Runs the frozen EMA policy from the same three checked starts with 100 sampler steps, FP32 and the original eight-action chunk.
5. Preserves raw predictions/inputs, videos, physical action errors, step telemetry, charts, reports and errors in one ZIP before optional previews.

These are fit-start diagnostics, not a held-out success benchmark. Runtime setup uses isolated Python 3.12.3 and the simulator pins from notebook 11. PyTorch 2.6.0/torchvision 0.21.0 CUDA-12.4 is an [official published pair](https://pytorch.org/get-started/previous-versions/). The baseline was trained in a newer GPU runtime; inference compatibility and rendering must still be checked by this cloud run. No bitwise cross-runtime equivalence is claimed. Setup downloads several GB and the 100-step full-model comparisons can take substantial time.''')
cell('code', r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
import urllib.request

CONFIG = dict(checkpoint_sha256='da151b03703763f29bff407b246b52c8750fa7a232c076b25310d86812f71595',
    closed_loop_sampler_steps=100, offline_sampler_steps=[100,20], offline_indices=[0,40,80], offline_draws=1)
working = Path('/kaggle/working')
if not working.is_dir(): raise RuntimeError('Import this notebook into Kaggle with GPU and Internet enabled')
run_root = working/'sg-recover-can-matched-policy'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
(run_root/'config.json').write_text(json.dumps(CONFIG,indent=2)+'\n')
dataset = checkpoint = None
datasets, checkpoints = [], []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try: value=json.loads(path.read_text())
    except (OSError,ValueError): continue
    if value.get('kind')=='selective_official_demonstration_preparation' and value.get('status')=='prepared': datasets.append(path.parent)
for path in Path('/kaggle/input').rglob('checkpoints.json'):
    try: record=json.loads(path.read_text())['best']
    except (OSError,ValueError,KeyError,TypeError): continue
    candidate=path.parent/'best.pt'
    if (record.get('sha256')==CONFIG['checkpoint_sha256'] and record.get('identity',{}).get('task')=='can'
            and candidate.is_file()): checkpoints.append(candidate)
if len(datasets)==1: dataset=datasets[0]
if len(checkpoints)==1: checkpoint=checkpoints[0]
print('Dataset candidates:',len(datasets),'baseline checkpoint candidates:',len(checkpoints))
print('Dataset:',dataset,'\nCheckpoint:',checkpoint,'\nOutput:',run_root)
if dataset is None or checkpoint is None:
    print('Attach exactly one prepared Dataset and the full notebook-08 output; setup will be skipped and an error report archived.')
print('Frozen-policy diagnosis only. No training.')
''')
cell('markdown', '''## Setup with early GPU and input checks

Source files are saved before setup. Python, pip caches and native packages stay under /tmp. The GPU is probed before large PyTorch downloads. Any handled setup/import/input error still reaches the archive cell. Keep logs if an installation or runtime check fails.''')
setup = r'''
code_root=run_root/'runtime-code'
for name,text in EMBEDDED.items():
    path=code_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
(run_root/'source-manifest.json').write_text(json.dumps(SOURCE_IDENTITY,indent=2)+'\n')
(run_root/'requirements.txt').write_text(REQUIREMENTS)
SETUP_OK=False
temporary=Path('/tmp')/('sg-recover-matched-policy-'+run_root.name)
bootstrap=temporary/'bootstrap'
environment=dict(os.environ,PYTHONPATH=str(bootstrap),UV_PYTHON_INSTALL_DIR=str(temporary/'python'),
    UV_CACHE_DIR=str(temporary/'uv-cache'),PIP_CACHE_DIR=str(temporary/'pip-cache'),
    MUJOCO_GL='egl',MPLBACKEND='Agg',PYTHONUNBUFFERED='1',WANDB_MODE='disabled',CUBLAS_WORKSPACE_CONFIG=':4096:8')
def command(arguments):
    result=subprocess.run(list(map(str,arguments)),env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    with (run_root/'bootstrap.log').open('a') as log:
        log.write('$ '+' '.join(map(str,arguments))+'\n'+result.stdout+'\n')
    if result.returncode:
        print(result.stdout[-12000:]);raise RuntimeError('Setup failed; bootstrap.log retained')
    return result.stdout
try:
    if dataset is None or checkpoint is None: raise RuntimeError('Missing or ambiguous prepared Dataset / notebook-08 full output')
    if shutil.disk_usage('/tmp').free < 12*1024**3: raise RuntimeError('At least 12 GiB of temporary storage is required')
    print(command(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader']))
    command([sys.executable,'-m','pip','install','--target',bootstrap,'uv==0.9.18'])
    uv=[sys.executable,'-m','uv']
    command([*uv,'python','install','3.12.3'])
    venv=temporary/'venv';command([*uv,'venv','--python','3.12.3','--seed',venv])
    python=venv/'bin/python'
    command([python,'-m','pip','install','cmake==3.31.6','setuptools==80.9.0','wheel==0.45.1'])
    cmake_bin=command([python,'-c','import cmake; print(cmake.CMAKE_BIN_DIR)']).strip()
    environment['PATH']=cmake_bin+os.pathsep+str(venv/'bin')+os.pathsep+os.environ.get('PATH','')
    command([python,'-m','pip','install','--no-build-isolation','egl_probe==1.0.2'])
    command([python,'-m','pip','install','torch==2.6.0','torchvision==0.21.0','--index-url','https://download.pytorch.org/whl/cu124'])
    command([python,'-m','pip','install','-r',run_root/'requirements.txt'])
    (run_root/'resolved-packages.txt').write_text(command([python,'-m','pip','freeze']))
    source_root=run_root/'upstream-source'
    for name,expected in UPSTREAM_MANIFEST['files'].items():
        url=f"https://raw.githubusercontent.com/CXU-TRI/FAIL-Detect/{UPSTREAM_MANIFEST['revision']}/{name}"
        with urllib.request.urlopen(url,timeout=60) as response: data=response.read(4*1024*1024+1)
        if len(data)>4*1024*1024 or hashlib.sha256(data).hexdigest()!=expected: raise ValueError('Upstream source integrity mismatch: '+name)
        path=source_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        parent=path.parent
        while parent!=source_root:
            if parent.name!='configs_robomimic': (parent/'__init__.py').touch(exist_ok=True)
            parent=parent.parent
    (source_root/'source-manifest.json').write_text(json.dumps(UPSTREAM_MANIFEST,indent=2)+'\n')
    environment['PYTHONPATH']=str(code_root)+os.pathsep+str(source_root)
    probe=command([python,'-c',"import torch, torchvision, robosuite, mujoco, compare_can_policy; from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy; assert torch.cuda.is_available(), 'Enable GPU accelerator'; print('Imports and CUDA passed:',torch.__version__,torch.cuda.get_device_name(0))"])
    (run_root/'import-probe.log').write_text(probe);print(probe[-1800:]);SETUP_OK=True
except Exception as error:
    (run_root/'setup-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
    print('SETUP FAILED. Continue to archive; no training has started.')
'''
cell('code', 'EMBEDDED = '+repr(embedded)+'\nSOURCE_IDENTITY = '+repr(identity)+'\nUPSTREAM_MANIFEST = '+repr(manifest)+'\nREQUIREMENTS = '+repr(requirements)+'\n'+setup)
cell('markdown', '''## Run controls, image interventions and frozen rollouts

Original demonstrations must succeed with checked starts before policy inference. The diagnostic then keeps the checkpoint frozen throughout. Offline image conditions share sampler noise seeds. Fully live rollout histories use every physical observation and exactly one OpenGL-to-stored row flip; the first history repeats frame zero. All controls and policy episodes save videos. A partial error remains visible in status and logs.''')
cell('code', r'''
returncode=None
if SETUP_OK:
    try:
        with (run_root/'comparison-process.log').open('w') as log:
            process=subprocess.Popen([str(python),str(code_root/'compare_can_policy.py'),'--dataset',str(dataset),
                '--checkpoint',str(checkpoint),'--source-root',str(source_root),'--config',str(run_root/'config.json'),
                '--output',str(run_root/'artifacts')],env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            returncode=process.wait()
    except Exception as error:
        (run_root/'launch-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
else: print('Comparison skipped; setup/input error will be included in the report.')
status=dict(kind='frozen_can_comparison_notebook',setup_ok=SETUP_OK,returncode=returncode,training_started=False)
summary=run_root/'artifacts/summary.json'
if summary.exists(): status['diagnostic']=json.loads(summary.read_text())
(run_root/'pipeline-status.json').write_text(json.dumps(status,indent=2)+'\n')
print('Process return code:',returncode,'; no training started.')
''')
cell('markdown', '''## Archive everything needed for diagnosis

Download **sg-recover-can-matched-policy-report.zip** from the completed saved version's Output. The ZIP contains available source/provenance, raw prediction/input NPZs, reference and policy videos, JSONL/CSV telemetry, figures and reports. It excludes weights, the Dataset and temporary package caches. The archive is created before optional display, including after handled setup or process failure. Keep this saved version; do not launch a duplicate run merely to download results.''')
archive = next(code for code in base_codes if 'from zipfile import ZipFile' in code)
archive = archive.replace('sg-recover-can-replay-diagnostic-report.zip', 'sg-recover-can-matched-policy-report.zip')
cell('code', archive)
cell('markdown', '''## Optional tables and all saved figures/videos

Fit-start results cannot establish a held-out success rate. Compare stored versus live-RGB errors and the offline sampler ablation before interpreting a poor rollout. No single chart proves a unique failure cause. The ZIP already exists if these previews fail.''')
preview = base_codes[-1].replace("'replay-table.csv'", "'policy-episodes.csv'")
preview = preview.replace("if (folder/'policy-episodes.csv').exists():display(pd.read_csv(folder/'policy-episodes.csv'))",
    "for name in ('policy-episodes.csv','offline-summary.csv'):\n        if (folder/name).exists():display(pd.read_csv(folder/name))")
cell('code', preview)
notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python', version='3'), accelerator='GPU'), nbformat=4, nbformat_minor=5)
target = root/'experiments/2_can_policy/notebooks/12_can_matched_policy_comparison.ipynb'
target.write_bytes((json.dumps(notebook, indent=1, ensure_ascii=False)+'\n').encode('utf-8'))
print(target)
