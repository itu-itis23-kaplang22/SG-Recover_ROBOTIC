"""Generate the self-contained streaming data adapter audit notebook."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
source = (root/'src/sg_recover/training_data.py').read_text(encoding='utf-8')
cells = []
def cell(kind, text):
    item = dict(cell_type=kind, id=f'inputs-{len(cells):02d}', metadata={}, source=text.strip()+'\n')
    if kind == 'code':
        item.update(outputs=[], execution_count=None)
    cells.append(item)

cell('markdown', '''# SG-Recover: Verify real training inputs

Use a private CPU notebook with Internet enabled. Attach exactly one prepared demonstration Dataset. Run after notebook 02 passes. No GPU training or simulator installation is performed here.

This audit checks 7D/10D absolute-action rotation roundtrips on all trajectories, padded 16-step windows, two stored camera observations, the execution slice [1:9], and fit-only normalizers. Numerical conversion tests do not establish legacy/modern scene equivalence or full policy compatibility. Only small audit outputs are saved; image data stays in the input mount.''')
cell('code', r'''
from pathlib import Path
from datetime import datetime, timezone
import importlib.util
import json
import subprocess
import sys
import types
import hashlib

working = Path('/kaggle/working')
if not working.is_dir():
    raise RuntimeError('Run on Kaggle with the prepared Dataset attached.')
missing = [pin for key,pin in {'h5py':'h5py>=3.7,<4', 'scipy':'scipy>=1.10,<2', 'numpy':'numpy>=1.23,<3'}.items()
           if importlib.util.find_spec(key) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
candidates = []
for path in Path('/kaggle/input').rglob('manifest.json'):
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        continue
    if manifest.get('kind') == 'selective_official_demonstration_preparation':
        candidates.append(path.parent)
if len(candidates) != 1:
    raise RuntimeError(f'Attach exactly one prepared Dataset; found {len(candidates)}.')
dataset = candidates[0]
output = working/'sg-recover-training-inputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
print('Dataset:', dataset)
''')
cell('code', 'module_source = '+repr(source)+r'''
module = types.ModuleType('sg_recover_training_inputs')
exec(compile(module_source, 'training_data.py', 'exec'), module.__dict__)
report = module.audit_training_inputs(dataset, output)
(output/'training_data-source.py').write_text(module_source)
(output/'implementation-sha256.txt').write_text(hashlib.sha256(module_source.encode()).hexdigest()+'\n')
print('FINAL STATUS:', report['status'])
print('Training started:', report['training_started'])
''')
cell('markdown', '''## Download and retain the report

The next cell creates a ZIP of this run only. Download it, save the notebook version, and retain the archive for the repository. Normalizers have been fitted to the fixed 160 training trajectories per task. Validation may fall outside the training range and must not be clipped or included in fitting.

Next gate: instantiate the intended full image encoder and flow network on one GPU, verify finite forward/backward passes and optimizer updates, and compare uninterrupted versus resumed training. This notebook does not implement that GPU pilot or establish trained-policy success.''')
cell('code', r'''
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink, display
import os
archive = working/'sg-recover-training-inputs-report.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
    for path in output.rglob('*'):
        if path.is_file():
            zipped.write(path, Path(output.name)/path.relative_to(output))
os.chdir(working)
display(FileLink(archive.name))
''')
notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
    metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info={'name':'python'}))
(root/'experiments/1_data/notebooks/03_training_input_check.ipynb').write_text(json.dumps(notebook, indent=1)+'\n', encoding='utf-8')
