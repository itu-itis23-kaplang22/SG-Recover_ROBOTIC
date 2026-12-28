from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parents[2]
module_source=(root/'src/sg_recover/data.py').read_text(encoding='utf-8')

def md(source):return {'cell_type':'markdown','metadata':{},'source':source.strip()+'\n'}
def code(source):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':source.strip()+'\n'}

setup=r'''
from pathlib import Path
from importlib import metadata
import importlib.util
import json
import subprocess
import sys

working = Path('/kaggle/working')
if not working.is_dir():
    raise RuntimeError('Run this notebook on Kaggle with CPU and Internet enabled.')
if importlib.util.find_spec('torch') is not None:
    import torch
    if torch.cuda.is_available():
        raise RuntimeError('Disable the GPU for data preparation, restart the session, and rerun.')
requirements = {'numpy': 'numpy>=1.23,<3', 'h5py': 'h5py>=3.7,<4'}
missing = [pin for module, pin in requirements.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
print('Data preparation uses CPU only.')
print({name: metadata.version(name) for name in requirements})
DATASET_DIR = working / 'sg-recover-dataset'
print('Output Dataset directory:', DATASET_DIR)
'''
helper="import types\nimport hashlib\n\nmodule_source = "+repr(module_source)+"\n\npreparation = types.ModuleType('sg_recover_data_preparation')\nexec(compile(module_source, 'sg_recover_data_preparation.py', 'exec'), preparation.__dict__)\nimplementation_hash = hashlib.sha256(module_source.encode()).hexdigest()\nprint('Preparation implementation SHA-256:', implementation_hash)\n"
download=r'''
manifest = preparation.prepare_dataset(
    DATASET_DIR,
    tasks=('can', 'square'),
    implementation_sha256=implementation_hash,
)
print('\nPreparation status:', manifest['status'])
for task, record in manifest['tasks'].items():
    print(task, {
        'file_bytes': record['file_bytes'],
        'sha256': record['sha256'],
        'zip_crc_verified': record['zip_crc_verified'],
        'schema_audit_passed': record['schema_audit']['passed'],
        'demonstrations': record['schema_audit'].get('demonstrations'),
        'issues': record['schema_audit']['issues'],
    })
print('HTTP payload bytes received:', manifest['http_payload_bytes_received'])
print('Dataset directory:', DATASET_DIR)
print('No model training has started.')
'''
summary=r'''
files = [str(path.relative_to(DATASET_DIR)) for path in sorted(DATASET_DIR.rglob('*'))
         if path.is_file() and not path.name.endswith('.partial')]
summary = [
    '# SG-Recover demonstration preparation', '',
    'Source: https://diffusion-policy.cs.columbia.edu/data/training/robomimic_image.zip',
    f"Preparation status: {manifest['status']}",
    'Only the Can/Square proficient-human absolute-action members were selected.',
    'ZIP length/CRC was checked and SHA-256 was computed during extraction.',
    'No independent upstream SHA-256 manifest was available.',
    'Whole-trajectory fit/validation lists are written only when the schema/success audit passes.',
    'Legacy/modern scene equivalence and model training are still pending.', '',
    'Files:', *['- ' + name for name in files],
]
(DATASET_DIR / 'README.md').write_text('\n'.join(summary) + '\n')
print('\n'.join(summary))
if manifest['status'] != 'prepared':
    print('\nReview manifest.json issues before training or presenting this as a validated training dataset.')
'''
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'cells':[
md('''# SG-Recover: Prepare the Can/Square demonstration Dataset

Use a **private CPU notebook with Internet enabled**. Start with **Save Version > Save & Run All** to execute and retain a reproducible output version. No input dataset or private GitHub token is required.

The official ZIP contains many tasks and is about 84.75 billion bytes. This notebook streams only `can/ph/image_abs.hdf5` and `square/ph/image_abs.hdf5`: about 1.07 GB compressed network payload and 4.61 GB of output files. It does not download the complete archive or start training. Extra traffic is possible for retries.

The free-space check reserves 2 GiB beyond remaining file sizes. Verified completed task files can be reused; an interrupted unverified member restarts. A fresh Kaggle session may not retain an earlier interactive run, so saving the output version is essential.'''),
md('## 1. Check the CPU environment\n\nOnly small missing NumPy/HDF5 dependencies are installed. GPU quota is not needed for this stage.'),
code(setup),
md('''## 2. Load the self-contained preparation implementation

The implementation is embedded from `src/sg_recover/data.py` so this notebook can run without repository credentials. Its SHA-256 is recorded in the output manifest. HTTP Range responses, request/transfer caps, destination integrity checks and disk-space checks prevent a full-archive fallback.'''),
code(helper),
md('''## 3. Stream, verify and audit the two selected files

Progress lines report uncompressed bytes written. Each file is checked against the ZIP length/CRC and assigned a computed SHA-256 for later reuse. The audit checks 200 trajectories, finite 7D actions, image/proprioception shapes, absolute-action metadata and positive reward evidence.

Fit/validation IDs use a whole-trajectory 160/40 split with seed 1103. HDF5 masks and file contents are not modified. If the source schema differs, retain the manifest and resolve the reported issues before training.'''),
code(download),
md('## 4. Write a Dataset summary'),
code(summary),
md('''## 5. Save the result as a private Kaggle Dataset

After the saved notebook version finishes, open its **Output** tab and choose **Create Dataset**. Select the `sg-recover-dataset` directory and use the title **SG-Recover Demonstrations** with **Private** visibility.

Keep both HDF5 files, `manifest.json`, `README.md` and the `splits` directory together. If the manifest says `needs_review`, resolve those issues before using the data for training.

Attach the resulting exact Dataset version as input to the later training notebook. Its files will appear under `/kaggle/input/<dataset-slug>/`. Use the mounted files directly rather than copying them into the training output directory.

A successful preparation run validates this raw-data schema and integrity; it does not verify policy adapters, simulator equivalence or learned-policy task success.''')
]}
for c in nb['cells']:
    if c['cell_type']=='code':compile(c['source'],'data-notebook-cell','exec')
    c['id']=hashlib.sha256(c['source'].encode()).hexdigest()[:12]
(root/'experiments/1_data/notebooks/01_prepare_dataset.ipynb').write_text(json.dumps(nb,indent=2)+'\n',encoding='utf-8',newline='\n')
print('Created English data-preparation notebook:',len(nb['cells']),'cells')
