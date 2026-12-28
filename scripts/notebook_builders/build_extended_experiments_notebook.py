"""Build a separate fresh-seed Can parameter-ablation / larger-grid workflow."""
import argparse,ast,hashlib,json,sys
from pathlib import Path

root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,default=root);source=p.parse_args().source_root
sys.path.insert(0,str(root/'src'))
from sg_recover.extended_records import make_protocol

# Materialize a separately reviewable runner. Never patch the running notebook-17 source.
runtime=(source/'scripts/run_can_comparison.py').read_text(encoding='utf-8')
def replace_once(before,after):
    global runtime
    if runtime.count(before)!=1:raise ValueError('Unexpected comparison runtime contract: '+before[:70])
    runtime=runtime.replace(before,after,1)
runtime=runtime.replace('from sg_recover.comparison_records import','from sg_recover.extended_records import')
replace_once('One/two-GPU exploratory Can comparison, with all component contrasts and evidence.',
    'Independent fresh-seed Can parameter ablations or a larger seven-method grid.')
replace_once("result=run_episode(adapter,models,band,Method(method),job['seed'],job['condition'],Config())",
    "result=run_episode(adapter,models,band,Method(protocol['variants'][method]['method']),job['seed'],job['condition'],Config(**protocol['variants'][method]['config']))")
replace_once("atomic_json(folder/'in-progress.json',row)",
    "row['variant_configuration']=protocol['variants'][method]\n        atomic_json(folder/'in-progress.json',row)")
replace_once("workers=protocol['workers'],source_hashes=protocol['source_hashes'],correction_only=protocol['correction_only'])",
    "workers=protocol['workers'],source_hashes=protocol['source_hashes'],correction_only=protocol['correction_only'],mode=protocol['mode'])")
replace_once("len(jobs(protocol))*7", "len(jobs(protocol))*len(protocol['methods'])")
runtime=runtime.replace('all four predeclared contrasts','all predeclared contrasts')
replace_once("sum(e.get('selection_mode')=='failure_aware' and e.get('failed_counterparts',0)>0 for e in actions)",
    "sum(e.get('selection_mode')=='failure_aware' and e.get('failed_counterparts',0)>0 and protocol['variants'][method]['config']['penalty']>0 for e in actions)")
runtime=runtime.replace('completed_exploratory_grid','completed_declared_can_grid').replace('partial_or_error_exploratory_grid','partial_or_error_declared_can_grid')
runtime=runtime.replace('This is an exploratory Can-only grid','This is a declared Can-only grid')
runtime=runtime.replace('partial-comparison-report.zip','partial-extended-report.zip')
runtime=runtime.replace('figsize=(15,5)','figsize=(max(15,len(methods)*1.5),5)').replace('figsize=(14,5)','figsize=(max(14,len(methods)*1.5),5)')
(root/'scripts/run_can_extended.py').write_text(runtime,encoding='utf-8',newline='\n')
base=json.loads((source/'experiments/5_comparison/notebooks/17_can_comparison_ablation.ipynb').read_text(encoding='utf-8'))
codes=[c['source'] for c in base['cells'] if c['cell_type']=='code']
setup=next(c for c in codes if c.startswith('EXPECTED_SOURCE ='))
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
    and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EXPECTED_SOURCE','EMBEDDED')}
embedded=values['EMBEDDED'];embedded.pop('run_can_comparison.py',None)
embedded['run_can_extended.py']=runtime
embedded['sg_recover/extended_records.py']=(root/'src/sg_recover/extended_records.py').read_text(encoding='utf-8')
hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in embedded.items()}
protocol=make_protocol(source_hashes=hashes)
cells=[]
def cell(kind,text):
    c=dict(cell_type=kind,id=f'extended-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
cell('markdown','''# SG-Recover: remaining Can parameter ablations or a fresh-seed larger grid

Same four real inputs as notebook 17, GPU and Internet. **Does not modify or duplicate notebook 17's seeds.** Choose the mode and budget before seeing these experiment outcomes.

- Default `MODE='ablations'`: K = 1/4/8/16; failure-memory lambda = 0/0.5/1/2; minimum checkpoint age = 8/16/32/64; early abort on/off. Twelve unique variants × five conditions × three fresh starts = **180 planned episodes**, seeds from 60000. The shared SG K=8 variant is the age-16/no-abort reference, not a repeated independent sample.
- Optional `MODE='main'`: all seven original methods, five conditions, **50 fresh starts = 1,750 Can episodes**, seeds from 52000. This is a separate run and requires a throughput/quota budget; selecting it does not guarantee it will finish within the soft limit. Square and initial-shift OOD verification remain separate commitments.

The rewind-depth experiment varies the **minimum eligible checkpoint age**, not a fixed physical rewind distance. Actual checkpoint phase deltas are retained. Everything else uses the same locked scene, score, sampler, candidate/retry/budget settings. The notebook never refits a policy, score or band.

Default four-hour soft evaluation limit, two GPU workers if available, intermediate archives, verified continuation and all per-episode/aggregate evidence. Errors/missing pairs and inactive ablations remain explicit. Save both completed and partial results. Do not change parameter values after inspecting outcomes.''')
init=codes[0]
init=init[init.index('DISCOVERY_SOURCE ='):]
start=init.index('PROTOCOL_TEMPLATE =');end=init.index('import math',start)
init=init[:start]+'PROTOCOL_TEMPLATE = '+repr(protocol)+'\n'+init[end:]
start=init.index('protocol=dict(PROTOCOL_TEMPLATE');end=init.index('\nif RESUME_RUN:',start)
init=init[:start]+r'''
protocol=dict(PROTOCOL_TEMPLATE)
if MODE=='main':
    protocol['mode']='main';protocol['kind']='can_extended_experiments_v2';protocol['scope']='can_fresh_seed_larger_grid'
    protocol['methods']=['policy','detect_stop','blind_retry','random_k','sg_recover','failure_aware','early_abort']
    standard=PROTOCOL_TEMPLATE['variants']['sg_k8']['config']
    protocol['variants']={name:dict(method=name,config=dict(standard)) for name in protocol['methods']}
    protocol['contrasts']=[['sg_recover','blind_retry'],['sg_recover','random_k'],['failure_aware','sg_recover'],['early_abort','sg_recover']]
    protocol['primary_contrasts']=protocol['contrasts'][:3];protocol['secondary_contrast']=protocol['contrasts'][3]
elif MODE!='ablations':raise ValueError('Choose ablations or main')
protocol.update(seeds=list(range(60000 if MODE=='ablations' else 52000,(60000 if MODE=='ablations' else 52000)+SEEDS_PER_CONDITION)),
    max_hours=float(MAX_RUN_HOURS),workers=GPU_WORKERS)
'''+init[end:]
init=init.replace('sg-recover-comparison-ablation','sg-recover-extended-experiments').replace('sg-recover-comparison-input-check','sg-recover-extended-input-check')
init=init.replace('Full run only after four READY states and notebook-15 audit.','Full run only after four READY states. Keep this plan fixed.')
init=init.replace('episodes; exploratory Can-only','episodes; declared Can-only')
cell('code',"MODE = 'ablations'  # 'main' selects the 1,750-episode Can fallback grid.\nSEEDS_PER_CONDITION = 3 if MODE=='ablations' else 50\nMAX_RUN_HOURS = 4.0\nGPU_WORKERS = 2\nRESUME_RUN = None\n"+init)
cell('markdown','## Identity-preserving setup\n\nSame real policy, scores, calibration and upstream source. No duplicated notebook-17 source changes; each run has its own immutable manifest.')
body=setup[setup.index('try:\n    if not INPUTS_OK'):].replace('run_can_comparison','run_can_extended').replace('sg-recover-comparison-','sg-recover-extended-')
cell('code','EXPECTED_SOURCE = '+repr(values['EXPECTED_SOURCE'])+'\nEMBEDDED = '+repr(embedded)+r'''
SETUP_OK=False
code_root=run_root/'runtime-code'
for name,text in EMBEDDED.items():
    path=code_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
(run_root/'runtime-source-hashes.json').write_text(json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in EMBEDDED.items()},indent=2)+'\n')
'''+body)
cell('markdown','## Run the declared grid\n\nPairing, source/artifact identities, all physical telemetry/videos and the cumulative 400-step budget are retained. Actual candidate count and memory counterpart use are logged. Small-N ablations remain exploratory.')
cell('code',codes[2].replace('run_can_comparison.py','run_can_extended.py'))
cell('markdown','## Archive before previews\n\nDownload **sg-recover-extended-experiments-report.zip**; intermediate partial-extended-report.zip is refreshed during evaluation. Actual completed counts, not selected plan size, determine what can be claimed.')
cell('code',codes[-2].replace('sg-recover-comparison-ablation-report.zip','sg-recover-extended-experiments-report.zip'))
cell('markdown','## Tables, figures and first eight videos\n\nAll videos remain archived. Parameter-contrast family and missing-pair counts are explicit; full-proposal completion is never inferred from a partial Can run.')
cell('code',codes[-1])
target=root/'experiments/5_comparison/notebooks/19_can_parameter_ablations.ipynb'
target.write_text(json.dumps(dict(cells=cells,metadata=base['metadata'],nbformat=4,nbformat_minor=5),indent=1,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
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
