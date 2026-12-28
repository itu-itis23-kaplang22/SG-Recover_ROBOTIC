"""Build no-input CPU notebook 16 using the verified notebook-14 runtime."""
import argparse,ast,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,default=root);source=p.parse_args().source_root
nb=json.loads((source/'experiments/4_rewind/notebooks/14_physical_rewind_probe.ipynb').read_text(encoding='utf-8'))
codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];setup=next(c for c in codes if 'EMBEDDED =' in c)
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
    and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EMBEDDED','REQUIREMENTS','METADATA')}
embedded=values['EMBEDDED'];embedded.pop('probe_live_rewind.py',None)
for name in list(embedded):
    path=source/('src' if name.startswith('sg_recover/') else 'scripts')/name
    if path.exists() and not name.endswith('__init__.py'):embedded[name]=path.read_text(encoding='utf-8')
embedded['sg_recover/disturbances.py']=(root/'src/sg_recover/disturbances.py').read_text(encoding='utf-8')
embedded['probe_disturbances.py']=(root/'scripts/probe_disturbances.py').read_text(encoding='utf-8')
identity=dict(kind='disturbance_component_sources',files={k:hashlib.sha256(v.encode()).hexdigest() for k,v in embedded.items()})
cells=[]
def cell(kind,text):
    value=dict(cell_type=kind,id=f'disturbance-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)
cell('markdown','''# SG-Recover: disturbance mechanics while model artifacts are unavailable

**CPU / Accelerator NONE · Internet on · no inputs.** Use **Save Version → Save & Run All once**. No policy weights, scores, calibration or Dataset are required. This is independent of notebook 15.

The same seed and scripted hand commands are run in five fresh Can scenes: nominal; a one-time 4 cm object displacement; an initial 4 cm object shift; a four-step forced gripper opening; and a persistent 10 cm upward agentview shift. Each runs 100 physical steps, including a 30-step lift/return during steps 40–69 (zero based). The mid-rollout object/gripper events occur at cumulative step 48, inside that return motion. They must not retrigger when task phase/history is rewound.

These magnitudes are **provisional component-test settings**, not the locked main experimental grid. The initial shift is not yet proven outside the training distribution. Placement is checked against a coordinate envelope; collision-free placement is not certified. A hold-action script and physical rewind test mechanics only, not learned recovery ability or detection.

Each condition saves video, start/final images, camera/object/gripper traces, actual and requested gripper commands, events and CSV/JSONL. The ZIP is created before optional previews and includes handled failures.''')
cell('code',codes[0].replace('sg-recover-physical-rewind','sg-recover-disturbance-probe'))
cell('markdown','## CPU setup\n\nReuses the successful notebook-14 Python/simulator family. Source, metadata and errors are preserved before any optional preview.')
body=setup[setup.index('code_root='):].replace('sg-recover-physical-rewind-','sg-recover-disturbance-probe-')
body=body.replace('import probe_live_rewind; print("CPU physical rewind imports passed")','import probe_disturbances; print("CPU disturbance imports passed")')
cell('code','EMBEDDED = '+repr(embedded)+'\nSOURCE_IDENTITY = '+repr(identity)+'\nREQUIREMENTS = '+repr(values['REQUIREMENTS'])+'\nMETADATA = '+repr(values['METADATA'])+
    "\n(run_root/'environment-metadata.json').write_text(json.dumps(METADATA,indent=2)+'\\n')\n"+body)
cell('markdown','## Five scenarios, with progress every twenty steps\n\nThe event clock counts every physical step, including return motion. Object/camera changes persist; observation refreshes never restore the scene.')
run=codes[2].replace('probe_live_rewind.py','probe_disturbances.py')
cell('code',run)
cell('markdown','## Report ZIP\n\nDownload **sg-recover-disturbance-probe-report.zip** from the saved output. Keep the version. A completed mechanics probe does not establish learned task success.')
cell('code',next(c for c in codes if 'from zipfile' in c).replace('sg-recover-physical-rewind-report.zip','sg-recover-disturbance-probe-report.zip'))
cell('markdown','## Per-condition table, figures and all five videos\n\nReview component checks, applied commands and event timestamps. Task success is a separate field and is not required by a mechanics check.')
cell('code',codes[-1].replace('physical-steps.csv','conditions.csv'))
nb.update(cells=cells);nb['metadata'].pop('accelerator',None)
target=root/'experiments/4_rewind/notebooks/16_disturbance_components.ipynb'
target.write_bytes((json.dumps(nb,indent=1,ensure_ascii=False)+'\n').encode('utf-8'));print(target)
