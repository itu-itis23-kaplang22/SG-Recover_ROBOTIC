"""Build a gated Square continuation/confirmation/score/calibration notebook."""
import argparse,ast,hashlib,json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,default=root);source=p.parse_args().source_root
base=json.loads((source/'experiments/5_comparison/notebooks/17_can_comparison_ablation.ipynb').read_text(encoding='utf-8'))
codes=[c['source'] for c in base['cells'] if c['cell_type']=='code']
setup=next(c for c in codes if c.startswith('EXPECTED_SOURCE ='))
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
    and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EXPECTED_SOURCE','EMBEDDED')}
embedded=values['EMBEDDED']
embedded.pop('run_can_comparison.py',None)
for name in ('square_scene','square_archive'):embedded[f'sg_recover/{name}.py']=(root/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
for name in ('square_evaluator','train_square_fast','collect_square_calibration'):
    embedded[name+'.py']=(root/f'scripts/{name}.py').read_text(encoding='utf-8')
for name in ('train_can_fast','collect_calibration'):
    embedded[name+'.py']=(source/f'scripts/{name}.py').read_text(encoding='utf-8')
cells=[]
def cell(kind,text):
    c=dict(cell_type=kind,id=f'square-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
cell('markdown','''# SG-Recover: Square policy, fresh confirmation, scores and real calibration

**Independent of the running Can experiment.** GPU and Internet required. Attach (1) the prepared Demonstrations Dataset with Square and (2) **full SG-04 output** with `artifacts/square/best.pt` and `checkpoints.json`; a later valid Square continuation is also accepted. Do not attach Can scores or a Can band as substitutes.

One notebook: named-state Square demonstration replay → fast Square continuation → live checkpoint selection → disjoint ten-start before/after confirmation → **if at least 6/10 confirmation successes with no errors**, fit Square logpZO/RND → collect 200 successful fresh Square rollouts and fit a separate 100/100 alarm band. The promotion gate is fixed before testing. A skipped/failed gate is retained, not called completed Square recovery.

Default training budget two hours, score fitting 200 epochs per model, calibration budget two hours. These are additional stages, not a promise of total runtime or successful learning. With two GPUs, training and selection run concurrently; with one, evaluation pauses training between epochs to avoid simultaneous training activations. All stages retain logs, metrics, videos and plots. Full weights stay in saved outputs; report ZIPs omit `.pt` files. This notebook does not yet execute Square recovery comparisons.''')
cell('code',r'''
TRAIN_HOURS=2.0
SCORE_EPOCHS=200
CALIBRATION_HOURS=2.0
PARENT=None  # Optional exact Square weights directory.
from pathlib import Path
from datetime import datetime,timezone
from importlib import metadata
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,os,shutil,subprocess,sys,traceback
from IPython.display import display,FileLink
working=Path('/kaggle/working')
if not working.is_dir():raise RuntimeError('Run this notebook on Kaggle')
run_root=working/'sg-recover-square-pipeline'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run_root.mkdir(parents=True)
datasets=[];parents=[]
for path in Path('/kaggle/input').rglob('manifest.json'):
    try:value=json.loads(path.read_text())
    except Exception:continue
    if isinstance(value,dict) and value.get('kind')=='selective_official_demonstration_preparation' and value.get('status')=='prepared' and (path.parent/'square/ph/image_abs.hdf5').is_file() and (path.parent/'splits/square.json').is_file():datasets.append(path.parent)
for path in Path('/kaggle/input').rglob('checkpoints.json'):
    try:
        record=json.loads(path.read_text())['best']
        if record['identity']['task']=='square' and record['kind']=='ema_policy_weights' and (path.parent/'best.pt').is_file():parents.append((record['step'],path.parent))
    except Exception:continue
if PARENT:
    parents=[item for item in parents if item[1]==Path(PARENT)]
parents.sort(key=lambda item:(item[0],str(item[1])),reverse=True)
dataset=datasets[0] if len(datasets)==1 else None
policy_dir=parents[0][1] if parents and (len(parents)==1 or parents[0][0]>parents[1][0]) else None
scores_dir=calibration_dir=None
INPUTS_OK=dataset is not None and policy_dir is not None
discovery=dict(dataset=[str(p) for p in datasets],square_parents=[dict(step=s,path=str(p)) for s,p in parents],ready=INPUTS_OK)
(run_root/'input-discovery.json').write_text(json.dumps(discovery,indent=2)+'\n')
print('DATASET:', 'READY' if dataset else 'MISSING/AMBIGUOUS')
print('SQUARE PARENT:', 'READY' if policy_dir else 'MISSING/AMBIGUOUS',policy_dir)
def command(arguments,*,env=None):
    arguments=list(map(str,arguments));print('SETUP START',' '.join(arguments),flush=True)
    try:result=subprocess.run(arguments,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
    except subprocess.TimeoutExpired as error:
        (run_root/'setup-timeout.txt').write_text(str(error.stdout or ''))
        raise RuntimeError('Setup command exceeded fifteen minutes') from error
    with (run_root/'bootstrap.log').open('a') as log:log.write('$ '+' '.join(arguments)+'\n'+result.stdout+'\n')
    print('SETUP END',result.returncode,flush=True)
    if result.returncode:raise RuntimeError(result.stdout[-12000:])
    return result.stdout
''')
body=setup[setup.index('try:\n    if not INPUTS_OK'):]
body=body.replace('Attach exactly one Dataset, selected policy, scores and completed calibration','Attach prepared Dataset and exactly one valid Square parent')
body=body.replace('sg-recover-comparison-','sg-recover-square-').replace('run_can_comparison','train_square_fast')
cell('markdown','## Verify GPU, bootstrap and pinned source\n\nSame verified runtime family; Square data and parent hashes are checked before optimization. Handled setup errors reach the report cell.')
cell('code','EXPECTED_SOURCE = '+repr(values['EXPECTED_SOURCE'])+'\nEMBEDDED = '+repr(embedded)+r'''
SETUP_OK=False
code_root=run_root/'runtime-code'
for name,text in EMBEDDED.items():
    path=code_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
(run_root/'runtime-source-hashes.json').write_text(json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in EMBEDDED.items()},indent=2)+'\n')
'''+body)
cell('markdown','## Square replay, continuation and held-out confirmation\n\nLong training is skipped if recorded starts/appearance cannot be mapped or valid recorded commands never succeed. Selection starts 43000–43009; fresh confirmation 44000–44009. Baseline and selected weights use identical live settings in the paired confirmation.')
cell('code',r'''
TRAIN_OK=False
gate=dict(status='not_started',long_training_allowed=False)
try:
    if SETUP_OK:
        code=stream([python,code_root/'square_evaluator.py','--dataset',dataset,'--output',run_root/'replay','--replay'],'square-replay.log')
        path=run_root/'replay/summary.json'
        verdict=json.loads(path.read_text())['verdict'] if path.is_file() else 'inconclusive'
        gate.update(status=verdict,long_training_allowed=code==0 and verdict=='simulator_usable')
        if gate['long_training_allowed']:
            config=dict(train_hours=TRAIN_HOURS,max_epochs=200,batch_size=64,workers=1,
                selection_seeds=list(range(43000,43010)),confirmation_seeds=list(range(44000,44010)),
                validation_windows=256,offline_windows=64,stop_success_rate=.8,evaluation_timeout_minutes=30)
            (run_root/'square-training-config.json').write_text(json.dumps(config,indent=2)+'\n')
            gpus=int(command([python,'-c','import torch; print(torch.cuda.device_count())'],env=environment).strip().splitlines()[-1])
            code=stream([python,code_root/'train_square_fast.py','--dataset',dataset,'--parent',policy_dir,
                '--source-root',source_root,'--output',run_root/'artifacts','--config',run_root/'square-training-config.json',
                '--scratch',temporary/'square-snapshots','--device','cuda:0','--evaluation-device','cuda:1' if gpus>1 else 'cuda:0'],'square-training.log')
            TRAIN_OK=code==0
except Exception as error:gate.update(error=str(error),traceback=traceback.format_exc())
(run_root/'replay-gate.json').write_text(json.dumps(gate,indent=2)+'\n')
print('Square training completed:',TRAIN_OK,'replay gate:',gate['status'])
''')
archive_module=(root/'src/sg_recover/square_archive.py').read_text(encoding='utf-8')
archive_function=next(ast.get_source_segment(archive_module,node) for node in ast.parse(archive_module).body
    if isinstance(node,ast.FunctionDef) and node.name=='snapshot_archive')
archive='from zipfile import ZipFile,ZIP_DEFLATED\n'+archive_function+"\narchive=working/'sg-recover-square-pipeline-report.zip'\ncount=snapshot_archive(run_root,archive)\nos.chdir(working)\nprint('Report ready:',round(archive.stat().st_size/1e6,2),'MB;',count,'files')\ndisplay(FileLink(archive.name))\n"

cell('markdown','## Intermediate report\n\nA report is saved before optional expensive downstream fitting. Actual `artifacts/square/best.pt` and `last.pt` remain in the full saved output.')
cell('code',archive)
cell('markdown','## Gated Square scores and real 100/100 calibration\n\nOnly the selected Square policy is frozen. No Can score or band is reused. All calibration trials are retained in seed order; fewer than 200 successes cannot produce a completed band. Gate failure keeps the baseline work and skips fitting rather than consuming the remaining budget blindly.')
cell('code',r'''
downstream=dict(status='skipped',reason='training_or_confirmation_gate_not_met')
try:
    summary_path=run_root/'artifacts/summary.json'
    result=json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    confirmation=result.get('confirmation') or {}
    if TRAIN_OK and confirmation.get('episodes')==10 and confirmation.get('errors')==0 and confirmation.get('successes',0)>=6:
        downstream.update(status='score_fitting',reason=None)
        (run_root/'score-config.json').write_text(json.dumps(dict(epochs=SCORE_EPOCHS,workers=1))+'\n')
        score_code=stream([python,code_root/'train_score_models.py','--task','square','--dataset',dataset,
            '--policy-dir',run_root/'artifacts/square','--source-root',source_root,'--output',run_root/'scores',
            '--config',run_root/'score-config.json','--device','cuda:0'],'square-scores.log')
        downstream['score_returncode']=score_code
        if score_code==0:
            (run_root/'calibration-config.json').write_text(json.dumps(dict(hours=CALIBRATION_HOURS))+'\n')
            downstream['calibration_returncode']=stream([python,code_root/'collect_square_calibration.py',
                '--dataset',dataset,'--policy-dir',run_root/'artifacts/square','--scores',run_root/'scores/square',
                '--source-root',source_root,'--output',run_root/'calibration','--config',run_root/'calibration-config.json'],'square-calibration.log')
            path=run_root/'calibration/summary.json'
            downstream['status']=json.loads(path.read_text())['status'] if path.is_file() else 'calibration_failed'
        else:downstream['status']='score_fit_failed'
except Exception as error:downstream.update(status='failed',error=str(error),traceback=traceback.format_exc())
(run_root/'pipeline-status.json').write_text(json.dumps(dict(setup_ok=SETUP_OK,training_ok=TRAIN_OK,downstream=downstream),indent=2)+'\n')
print(downstream)
''')
cell('markdown','## Final report before optional preview\n\nDownload **sg-recover-square-pipeline-report.zip**. Keep the full saved version for weights, feature tensors and any usable Square band. A completed baseline/score/band pipeline is not yet the seven-method Square recovery benchmark.')
cell('code',archive)
cell('markdown','## Tables, curves and selected video previews\n\nEvery generated video is retained; only eight are embedded to keep notebook output manageable.')
cell('code',r'''
try:
    import pandas as pd
    from IPython.display import Image,Video
    for path in (run_root/'artifacts/summary.json',run_root/'scores/square/summary.json',run_root/'calibration/summary.json'):
        if path.exists():print(path.parent.name);display(json.loads(path.read_text()))
    for path in sorted(run_root.rglob('*.csv')):
        if not path.name.endswith('-steps.csv'):print(path.relative_to(run_root));display(pd.read_csv(path).tail(20))
    for path in sorted(run_root.rglob('*.png')):
        if path.name in ('progress.png','band.png') or path.parent.name=='square':display(Image(filename=str(path)))
    videos=sorted(run_root.rglob('*.mp4'))
    print('Saved videos:',len(videos))
    for path in videos[:8]:print(path.relative_to(run_root));display(Video(str(path),embed=True,width=500))
except Exception as error:print('Optional preview unavailable:',error,'; report already saved.')
''')
target=root/'experiments/6_square/notebooks/18_square_training_pipeline.ipynb'
target.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python'),
    language_info=dict(name='python'),accelerator='GPU'),nbformat=4,nbformat_minor=5),indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
print(target)
