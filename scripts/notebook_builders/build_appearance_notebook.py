"""Build notebook 13 from the executed notebook-12 runtime, with paired workers."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,default=root)
source=parser.parse_args().source_root
nb=json.loads((source/'experiments/2_can_policy/notebooks/12_can_matched_policy_comparison.ipynb').read_text(encoding='utf-8'))
codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
setup=next(c for c in codes if 'EMBEDDED =' in c)
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EMBEDDED','UPSTREAM_MANIFEST','REQUIREMENTS')}
embedded=values['EMBEDDED']
for path in ('src/sg_recover/demo_look.py','src/sg_recover/appearance_records.py','scripts/compare_can_appearance.py'):
    embedded[path.split('/',1)[1]]= (root/path).read_text(encoding='utf-8')
identity=dict(kind='paired_appearance_runtime_sources',
    baseline_source='Executed notebook-12 implementation; unchanged frozen policy runner',
    contributor_appearance_source='Büşra: origin/fast-can-training commit 11b898f',
    files={name:hashlib.sha256(text.encode()).hexdigest() for name,text in embedded.items()})
cells=[]
def cell(kind,text):
    value=dict(cell_type=kind,id=f'appearance-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)
cell('markdown','''# SG-Recover: paired current versus recorded scene appearance

**GPU T4 x2 · Internet on · private notebook.** Attach **SG-Recover Demonstrations** and the **full saved notebook-08 output** containing the step-3,500 Can `best.pt` and `checkpoints.json`. No input from notebook 12 is required. Use **Save Version → Save & Run All once**.

This is Gonca's controlled appearance experiment, independent of Büşra's training. It reuses her floor/wall/light patch and the executed notebook-12 frozen-policy runner. With two GPUs, the two appearances run in separate processes concurrently, one GPU each. With one GPU they run sequentially to avoid loading two full models onto one card.

Both conditions use the same checkpoint, initial states, FP32, 100-step live sampler, policy-noise seeds, controllers and observation contracts. Each repeats three human-command controls, the same recorded-image interventions and three matched-start learned-policy episodes. Output includes both complete small reports, 18 videos, original prediction arrays and paired figures. No model training or new checkpoint selection occurs.

The audit permits only two texture-file edits and world lights. It records actual XML passed to compilation, verifies other fields match, preserves texture bytes/hashes and compares human-replay state traces across appearances. Changed image colors are not proof of improved task success. Three fit starts do not constitute a held-out benchmark.''')
cell('code',codes[0].replace("'sg-recover-can-matched-policy'","'sg-recover-can-appearance'").replace("print('Frozen-policy diagnosis only. No training.')","print('Two paired appearances; no training. Parallel processes use separate GPUs when available.')"))
cell('markdown','''## Verified notebook-12 package family and isolated setup

Python/packages are installed under /tmp, with the same pins as the completed baseline diagnosis. Setup/input errors still reach the archive. The pinned notebook-08 checkpoint remains read-only in Input. No GitHub or Kaggle token is required.''')
body=setup[setup.index('code_root='):].replace('sg-recover-matched-policy-','sg-recover-appearance-')
body=body.replace('import torch, torchvision, robosuite, mujoco, compare_can_policy;',
                  'import torch, torchvision, robosuite, mujoco, compare_can_policy, compare_can_appearance;')
cell('code','EMBEDDED = '+repr(embedded)+'\nSOURCE_IDENTITY = '+repr(identity)+'\nUPSTREAM_MANIFEST = '+repr(values['UPSTREAM_MANIFEST'])+'\nREQUIREMENTS = '+repr(values['REQUIREMENTS'])+'\n'+body)
cell('markdown','''## Run the two appearances, then check the paired controls

Each worker writes its own logs and full artifacts. On T4 x2, prefixes `current` and `recorded` identify concurrent output. A failed worker is reported as incomplete and does not prevent the other worker or ZIP export. Structural equality is checked in the construction hook; measured control trajectories must also agree before a paired result is accepted.''')
cell('code',r'''
from concurrent.futures import ThreadPoolExecutor
returncodes={}
def run_appearance(mode,device):
    folder=run_root/mode;folder.mkdir(parents=True,exist_ok=True)
    worker_environment=dict(environment,CUDA_VISIBLE_DEVICES=str(device),LP_NUM_THREADS='2',
        MUJOCO_EGL_DEVICE_ID='0',NUMBA_CACHE_DIR=str(folder/'.cache/numba'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    (folder/'worker-config.json').write_text(json.dumps(dict(appearance=mode,cuda_visible_devices=str(device),
        mujoco_egl_device_id=0,render_gpu_device_id=0),indent=2)+'\n')
    try:
        with (folder/'process.log').open('w') as log:
            process=subprocess.Popen([str(python),str(code_root/'compare_can_appearance.py'),'--appearance',mode,
                '--dataset',str(dataset),'--checkpoint',str(checkpoint),'--source-root',str(source_root),
                '--config',str(run_root/'config.json'),'--output',str(folder/'artifacts')],env=worker_environment,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                log.write(line);log.flush();print('['+mode+'] '+line,end='',flush=True)
            return process.wait()
    except Exception as error:
        (folder/'launch-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
        return -1
if SETUP_OK:
    try:
        gpu_count=int(command([python,'-c','import torch; print(torch.cuda.device_count())']).strip().splitlines()[-1])
        print('Visible GPUs:',gpu_count)
        if gpu_count>=2:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures={mode:executor.submit(run_appearance,mode,i) for i,mode in enumerate(('current','recorded'))}
                for mode,future in futures.items():returncodes[mode]=future.result()
        elif gpu_count==1:
            for mode in ('current','recorded'):returncodes[mode]=run_appearance(mode,0)
        else:raise RuntimeError('No GPU visible in the isolated runtime')
        result=subprocess.run([str(python),'-c',
            'import json,sys; from pathlib import Path; from sg_recover.appearance_records import summarize_appearance; '
            'print(json.dumps(summarize_appearance(Path(sys.argv[1]),json.loads(sys.argv[2])),indent=2))',
            str(run_root),json.dumps(returncodes)],env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (run_root/'paired-summary.log').write_text(result.stdout);print(result.stdout[-14000:])
        if result.returncode:raise RuntimeError('Paired summary failed; partial artifacts remain available')
    except Exception as error:
        (run_root/'comparison-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
else:print('Setup/input problem: comparisons skipped; a report will still be archived.')
(run_root/'pipeline-status.json').write_text(json.dumps(dict(setup_ok=SETUP_OK,returncodes=returncodes,training_started=False),indent=2)+'\n')
''')
cell('markdown','''## Save the report before previews

Download **sg-recover-can-appearance-report.zip** from the saved version's Output. Both conditions, partial failures, source identities, texture copies, telemetry, all predictions and media are included. The model weights, Dataset and package caches are excluded. Preserve the saved version even when the model fails the task.''')
archive=next(c for c in codes if 'from zipfile' in c).replace('sg-recover-can-matched-policy-report.zip','sg-recover-can-appearance-report.zip')
cell('code',archive)
cell('markdown','''## Paired table, all figures and all videos

The archive already exists. A completed experiment can have zero successes; completion and manipulation success are different fields. No result automatically launches training or accepts a final policy.''')
preview=codes[-1].replace("folder=run_root/'artifacts'","folder=run_root").replace("folder/'summary.json'","folder/'appearance-summary.json'")
preview=preview.replace("('policy-episodes.csv','offline-summary.csv')","('appearance-summary.csv','physics-replay-checks.csv')")
cell('code',preview)
target=root/'experiments/2_can_policy/notebooks/13_can_appearance_comparison.ipynb'
nb.update(cells=cells)
target.write_bytes((json.dumps(nb,indent=1,ensure_ascii=False)+'\n').encode('utf-8'))
print(target)
