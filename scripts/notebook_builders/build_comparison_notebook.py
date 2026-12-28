"""Build one Kaggle notebook for real Can comparisons, component ablations and evidence."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser();parser.add_argument('--source-root',type=Path,default=root)
source=parser.parse_args().source_root
sys.path.insert(0,str(root/'src'))
from sg_recover.comparison_records import make_protocol
base=json.loads((source/'experiments/4_rewind/notebooks/15_can_recovery_integration_pilot.ipynb').read_text(encoding='utf-8'))
codes=[''.join(c['source']) if isinstance(c['source'],list) else c['source'] for c in base['cells'] if c['cell_type']=='code']
setup=next(c for c in codes if c.startswith('EXPECTED_SOURCE ='))
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
    and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EXPECTED_SOURCE','EMBEDDED')}
embedded=values['EMBEDDED']
for name in list(embedded):
    if name=='sg_recover/__init__.py':continue
    candidate=source/('src' if name.startswith('sg_recover/') else 'scripts')/name
    if candidate.is_file():embedded[name]=candidate.read_text(encoding='utf-8')
for name in ('engine','comparison_records','disturbances'):
    embedded[f'sg_recover/{name}.py']=(root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
embedded.pop('run_can_recovery_pilot.py',None)
embedded['run_can_comparison.py']=(root/'scripts/run_can_comparison.py').read_text(encoding='utf-8')
hashes={name:hashlib.sha256(text.encode()).hexdigest() for name,text in embedded.items()}
protocol=make_protocol(source_hashes=hashes)
cells=[]
def cell(kind,text):
    value=dict(cell_type=kind,id=f'comparison-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)

cell('markdown','''# SG-Recover: real Can comparison and component ablations

**Run after notebook 15 has passed its integration audit.** Same four inputs: prepared Demonstrations, full selected SG-10 v3, full SG-09 scores and completed real alarm calibration. GPU T4 x2, Internet on. No training or calibration collection.

Seven methods × five conditions × **five paired starts = 175 planned episodes**. This is a **Can-only exploratory grid**, not the full Can-and-Square proposal or its 50-seed fallback. Magnitudes are fixed before outcomes; shifted-initial-pose membership outside the training distribution and collision-free placement are unverified. Do not change the settings after inspecting outcomes.

Three clean component contrasts: random-K versus score ranking; SG versus failed-action memory; SG versus early abort. Blind retry and policy-only are additional baselines. The early-abort method uses SG ranking, not the memory penalty. Nominal episodes with no actual intervention cannot establish recovery effectiveness.

One independent worker per available GPU, up to two, with explicit EGL renderer 0. Workers own complete seed/condition blocks. A **four-hour soft execution limit**, checked between episodes, may leave incomplete pairs; a 20-minute episode timeout produces a visible error, not a robot-failure outcome. No outcome-based stopping. Setup time is additional. Every completion is checkpointed and an intermediate report ZIP is refreshed. Worker logs identify loading, simulator reset, first step, every 40 steps and episode completion.

All videos, physical JSONL, actual/requested commands, initial-state identities, learned monitor/rewind/selection events, per-episode traces, raw tables, paired statistics, PNG/SVG figures and errors are retained. After a saved partial run, attaching its full output permits verified continuation of completed episodes; no new weights are needed.''')
init=codes[0].replace('sg-recover-real-recovery-pilot','sg-recover-comparison-ablation').replace('sg-recover-input-check.zip','sg-recover-comparison-input-check.zip')
init=init[:init.index('\ndef command(')]
cell('code','''# Set these BEFORE examining comparison outcomes. Defaults are exploratory.
SEEDS_PER_CONDITION = 5
MAX_RUN_HOURS = 4.0
GPU_WORKERS = 2
# Optional saved notebook-17 run root containing comparison-protocol.json.
RESUME_RUN = None
''' + init + '\nPROTOCOL_TEMPLATE = '+repr(protocol)+'\n'+r'''
import math
if not isinstance(SEEDS_PER_CONDITION,int) or not 1<=SEEDS_PER_CONDITION<=100:raise ValueError('Choose 1..100 paired starts')
if GPU_WORKERS not in (1,2) or not math.isfinite(MAX_RUN_HOURS) or not .1<=MAX_RUN_HOURS<=12:raise ValueError('Invalid declared time/worker limit')
protocol=dict(PROTOCOL_TEMPLATE,seeds=list(range(50000,50000+SEEDS_PER_CONDITION)),max_hours=float(MAX_RUN_HOURS),workers=GPU_WORKERS)
if RESUME_RUN:
    previous=Path(RESUME_RUN)
    if json.loads((previous/'comparison-protocol.json').read_text())!=protocol:raise ValueError('Resume requires identical protocol AND embedded runtime source')
    shutil.copytree(previous,run_root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.zip','*.partial'))
    (run_root/'input-discovery.json').write_text(json.dumps(discovery,indent=2)+'\n')
(run_root/'comparison-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
print('PLANNED:',len(protocol['seeds'])*len(protocol['conditions'])*len(protocol['methods']),'episodes; exploratory Can-only')
print('No model training. Full run only after four READY states and notebook-15 audit.')

def command(arguments,*,env=None):
    arguments=list(map(str,arguments))
    print('SETUP START:', ' '.join(arguments),flush=True)
    try:
        result=subprocess.run(arguments,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
    except subprocess.TimeoutExpired as error:
        with (run_root/'bootstrap.log').open('a') as log:log.write('TIMEOUT '+repr(arguments)+'\n'+str(error.stdout or '')+'\n')
        raise RuntimeError('Setup command exceeded 15 minutes; logs retained') from error
    with (run_root/'bootstrap.log').open('a') as log:log.write('$ '+' '.join(arguments)+'\n'+result.stdout+'\n')
    print('SETUP END:',result.returncode,flush=True)
    if result.returncode:raise RuntimeError(result.stdout[-12000:])
    return result.stdout
''')
cell('markdown','## Identical policy/score/calibration runtime family\n\nSetup stages are printed and each setup command has a 15-minute timeout. System Torch/CUDA packages are retained. Inputs and GPU availability are checked before simulator installation; errors still reach the ZIP cell.')
body=setup[setup.index('try:\n    if not INPUTS_OK'):]
body=body.replace('sg-recover-recovery-pilot-','sg-recover-comparison-').replace('run_can_recovery_pilot','run_can_comparison')
body=body.replace('.write_text(text)', ".write_text(text,encoding='utf-8')")
body=body.replace('    temporary =', "    print(command([sys.executable,'-c',\"import torch; assert torch.cuda.is_available(), 'Enable GPU'; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))\"]))\n    temporary =",1)
body=body.replace("    environment.update(PYTHONPATH=", "    environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=",1)
cell('code','EXPECTED_SOURCE = '+repr(values['EXPECTED_SOURCE'])+'\nEMBEDDED = '+repr(embedded)+r'''
SETUP_OK=False
code_root=run_root/'runtime-code'
for name,text in EMBEDDED.items():
    path=code_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
(run_root/'runtime-source-hashes.json').write_text(json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in EMBEDDED.items()},indent=2)+'\n')
'''+body)
cell('markdown','## Run all comparisons and ablations\n\nOne policy/score copy is loaded per GPU worker. The same initial-state hash is checked across methods. Resume reuses only completed episodes with matching protocol and evidence hashes; previous failed attempts are retained. Check progress and errors rather than interpreting silence as success.')
cell('code',r'''
returncode=None
if SETUP_OK:
    try:
        environment['MUJOCO_EGL_DEVICE_ID']='0'
        returncode=stream([python,code_root/'run_can_comparison.py','--dataset',dataset,'--policy-dir',policy_dir,
            '--scores',scores_dir,'--calibration',calibration_dir,'--source-root',source_root,
            '--output',run_root/'artifacts','--protocol',run_root/'comparison-protocol.json'],'comparison.log')
    except Exception as error:(run_root/'launch-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
(run_root/'pipeline-status.json').write_text(json.dumps(dict(setup_ok=SETUP_OK,returncode=returncode,training_started=False),indent=2)+'\n')
''')
cell('markdown','## Download all available evidence before previews\n\n**sg-recover-comparison-ablation-report.zip** includes all available results and retained errors, excluding weights/caches/other ZIPs. It does not imply all planned episodes completed. The run folder also contains **partial-comparison-report.zip**, refreshed during evaluation; preserve the saved version even if execution stops.')
module=(root/'src/sg_recover/comparison_records.py').read_text(encoding='utf-8')
snapshot=next(ast.get_source_segment(module,n) for n in ast.parse(module).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot_archive')
cell('code','from zipfile import ZipFile,ZIP_DEFLATED\n'+snapshot+r'''
archive=working/'sg-recover-comparison-ablation-report.zip'
count=snapshot_archive(run_root,archive)
os.chdir(working)
print('Report ready:',round(archive.stat().st_size/1e6,2),'MB;',count,'files')
display(FileLink(archive.name))
''')
cell('markdown','## Results, uncertainty, activation and sample videos\n\nAll videos remain in the ZIP. Only the first eight in deterministic path order are embedded here to avoid inflating notebook output. Tables retain planned/completed/error denominators and missing pairs. Tiny bootstrap intervals do not overcome the limitations of a small N; paired complete-case results can be biased by errors or missing runs.')
cell('code',r'''
try:
    import pandas as pd
    from IPython.display import Image,Video
    folder=run_root/'artifacts'
    for name in ('summary.json','progress.json'):
        if (folder/name).exists():display(json.loads((folder/name).read_text()))
    for name in ('method-summary.csv','ablation-comparisons.csv','episodes.csv'):
        if (folder/name).exists():print(name);display(pd.read_csv(folder/name))
    for path in sorted((folder/'figures').glob('*.png')):display(Image(filename=str(path)))
    videos=sorted((folder/'episodes').glob('*/rollout.mp4'))
    print('Saved videos:',len(videos),'; previewing at most eight. All are archived.')
    for path in videos[:8]:print(path.parent.name);display(Video(str(path),embed=True,width=500))
except Exception as error:print('Optional preview unavailable:',error,'; ZIP is already saved.')
''')
target=root/'experiments/5_comparison/notebooks/17_can_comparison_ablation.ipynb'
target.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5),indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
print(target)

# Dedicated rerun: preserve old outputs; never resume a different protocol.
correction=json.loads(target.read_text(encoding='utf-8'))
for c in correction['cells']:
    if c['cell_type']=='code' and 'PROTOCOL_TEMPLATE =' in c['source']:
        marker='\nif RESUME_RUN:'
        c['source']=c['source'].replace(marker,"\nprotocol['conditions']=['object_displacement','gripper_open']\nprotocol['correction_only']=True"+marker,1)
correction['cells'][0]['source']='# Corrected two-condition rerun — physical timing v2\n\nObject displacement: physical step 24. Gripper fault: physical steps 48–55 (eight commands). Same seeds, methods, models and budgets; only these two conditions are rerun. RESUME_RUN must be None for the first v2 run. Preserve all original evidence. This replay-informed correction must be disclosed; it is not an independent confirmatory experiment.\n\n'+correction['cells'][0]['source']
correction_target=target.with_name(target.stem+'_timing_v2.ipynb')
correction_target.write_text(json.dumps(correction,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
print(correction_target)
