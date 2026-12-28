"""Build notebook 14: CPU physical robot-only rewind, independent of training."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,default=root)
source=parser.parse_args().source_root
nb=json.loads((source/'experiments/2_can_policy/notebooks/11_can_replay_diagnostic.ipynb').read_text(encoding='utf-8'))
codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
setup=next(c for c in codes if 'EMBEDDED =' in c)
values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
    and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EMBEDDED','REQUIREMENTS')}
embedded=values['EMBEDDED']
for name in ('calibration','engine','ranking','rewind'):
    embedded[f'sg_recover/{name}.py']=(source/f'src/sg_recover/{name}.py').read_text(encoding='utf-8')
embedded['sg_recover/live_recovery.py']=(root/'src/sg_recover/live_recovery.py').read_text(encoding='utf-8')
embedded['probe_live_rewind.py']=(root/'scripts/probe_live_rewind.py').read_text(encoding='utf-8')
metadata=json.loads((source/'experiments/2_can_policy/evidence/2026-12-23-can-matched-policy/20261223T184726744729Z/artifacts/reference/demo_176/environment.json').read_text(encoding='utf-8'))['source_metadata']
identity=dict(kind='cpu_physical_rewind_probe_sources',files={name:hashlib.sha256(text.encode()).hexdigest() for name,text in embedded.items()})
cells=[]
def cell(kind,text):
    value=dict(cell_type=kind,id=f'physical-rewind-{len(cells):02d}',metadata={},source=text.strip()+'\n')
    if kind=='code':value.update(execution_count=None,outputs=[])
    cells.append(value)
cell('markdown','''# SG-Recover: physical robot-only rewind component check

**Accelerator NONE (CPU) · Internet on · no inputs needed.** Run this in a separate notebook while notebook 13 or Büşra's training runs. Use **Save Version → Save & Run All once**.

This tests the real simulator adapter and physical rewind independently of policy quality. It moves the robot 3 cm, executes a 5 cm lift/traverse/return path through ordinary controller steps and checks return accuracy. A second probe connects the actual recovery engine to the simulator with an explicitly scripted alarm and hold-action generator; it checks that a rewind consumes 30 steps within the same 80-step cumulative budget.

No learned policy, trained failure detector or real conformal calibration is used. This is an integration/component result, not manipulation success, calibrated detection or a demonstrated recovery advantage. Objects evolve physically; their state is never rewound. Workspace bounds are probe settings, not a collision-free planning guarantee. Source Can metadata is embedded from the verified notebook-12 report; no Dataset or model weights are needed.

Video, initial/final images, actual robot/object traces, JSONL/CSV logs, engine events, source/config/versions and an error record if needed are saved in the small report ZIP.''')
cell('code',r'''
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import subprocess
import sys
import traceback
working=Path('/kaggle/working')
if not working.is_dir():raise RuntimeError('Import into Kaggle with Accelerator NONE and Internet on')
run_root=working/'sg-recover-physical-rewind'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run_root.mkdir(parents=True)
print('Output:',run_root,'; CPU only, no inputs and no training.')
''')
cell('markdown','''## Reuse the notebook-11 CPU environment

Python 3.12.3 and the modern simulator are isolated under /tmp. Source and metadata are saved before setup. Any handled setup failure still proceeds to the report ZIP. No GPU/Torch dependency is installed.''')
body=setup[setup.index('code_root='):]
body=body.replace('sg-recover-cpu-replay-','sg-recover-physical-rewind-')
body=body.replace("if dataset is None:raise RuntimeError('Attach exactly one prepared demonstration Dataset before simulator setup')",
    "if METADATA.get('env_name')!='PickPlaceCan':raise RuntimeError('Expected embedded Can metadata')")
body=body.replace('import diagnose_can_replay; print("CPU replay imports passed")','import probe_live_rewind; print("CPU physical rewind imports passed")')
cell('code','EMBEDDED = '+repr(embedded)+'\nSOURCE_IDENTITY = '+repr(identity)+'\nREQUIREMENTS = '+repr(values['REQUIREMENTS'])+'\nMETADATA = '+repr(metadata)+
    "\n(run_root/'environment-metadata.json').write_text(json.dumps(METADATA,indent=2)+'\\n')\n"+body)
cell('markdown','''## Execute the physical motion and scripted engine control

Policy actions and rewind commands share the same adapter and step accounting. The controller pose uses the grip-site quaternion, while policy history keeps the legacy body quaternion. There is no body/site substitution, mid-episode reset or object-state restoration.''')
cell('code',r'''
returncode=None
if SETUP_OK:
    try:
        with (run_root/'probe-process.log').open('w') as log:
            process=subprocess.Popen([str(python),str(code_root/'probe_live_rewind.py'),
                '--metadata',str(run_root/'environment-metadata.json'),'--output',str(run_root/'artifacts')],
                env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            returncode=process.wait()
    except Exception as error:
        (run_root/'launch-error.json').write_text(json.dumps(dict(error=str(error),traceback=traceback.format_exc()),indent=2)+'\n')
else:print('Setup failed; the ZIP still preserves available source and error logs.')
(run_root/'pipeline-status.json').write_text(json.dumps(dict(setup_ok=SETUP_OK,returncode=returncode,
    training_started=False,learned_policy_loaded=False,real_detector_used=False),indent=2)+'\n')
''')
cell('markdown','''## Archive before optional display

Download **sg-recover-physical-rewind-report.zip** from this saved version's Output. It is independent of notebook 13's result and needs no trained weights. A passing probe validates physical wiring only; it does not complete the learned recovery experiment.''')
cell('code',next(c for c in codes if 'from zipfile' in c).replace('sg-recover-can-replay-diagnostic-report.zip','sg-recover-physical-rewind-report.zip'))
cell('markdown','''## Actual motion traces and video

The ZIP already exists. Inspect motion return accuracy, actual Can motion and engine rewind/cumulative counts. A scripted alarm is never reported as a learned detector result.''')
cell('code',codes[-1].replace('replay-table.csv','physical-steps.csv'))
nb.update(cells=cells)
target=root/'experiments/4_rewind/notebooks/14_physical_rewind_probe.ipynb'
target.write_bytes((json.dumps(nb,indent=1,ensure_ascii=False)+'\n').encode('utf-8'));print(target)
