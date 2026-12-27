# Export the completed Square run, including its videos

The first intermediate Square archive used a generic active-video filter that expected `episode.json` beside a video. Square produces `seed-N.json` and, for calibration, records in a sibling `episodes/` directory. The supplied training report therefore omitted videos even though the episode producer saves them to the full output. Do not rerun training merely to rebuild a ZIP.

Future notebook-18 exports now recognize these finalized per-seed records. That repository update does not alter a currently running notebook's embedded archive code.

For the existing run, **wait until the pipeline finishes and the kernel is idle**, then run this one extra cell at the end of the same notebook. Do not restart the session. If the original session has ended, attach the **full saved notebook-18 output** to a CPU notebook and run this cell there; the small intermediate report ZIP cannot supply missing videos or weights.

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json, os
from IPython.display import display, FileLink

RUN_ROOT = None  # Optional exact completed Square run directory.
working = Path('/kaggle/working')
candidates = []
if RUN_ROOT:
    candidates = [Path(RUN_ROOT)]
else:
    for base in (working/'sg-recover-square-pipeline', Path('/kaggle/input')):
        if not base.exists():
            continue
        for status in base.rglob('pipeline-status.json'):
            root = status.parent
            summary = root/'artifacts/summary.json'
            try:
                value = json.loads(summary.read_text())
                if value.get('kind') == 'fast_square_training' and value.get('status') == 'completed_stage':
                    candidates.append(root)
            except (OSError, ValueError):
                continue
if not candidates:
    raise RuntimeError('Wait for the pipeline to finish, or attach its FULL saved output in this session.')
source = sorted(set(candidates), key=lambda p: (p.name, str(p)))[-1]
videos = list(source.rglob('*.mp4'))
if not videos:
    raise RuntimeError('No MP4 files in this source. Use the full notebook output, not the intermediate report ZIP.')
archive = working/'sg-recover-square-full-report.zip'
inventory = []
with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=1) as zipped:
    for file in sorted(source.rglob('*')):
        if not file.is_file() or any(part in ('.cache', '__pycache__') for part in file.parts):
            continue
        if file.suffix in ('.pt', '.zip', '.partial', '.pyc') or file.name == 'archive-inventory.json':
            continue
        data = file.read_bytes()
        relative = file.relative_to(source).as_posix()
        zipped.writestr(relative, data)
        inventory.append(dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    zipped.writestr('archive-inventory.json', json.dumps(inventory, indent=2)+'\n')
print('Source:', source)
print('Videos:', len(videos), 'Archive MB:', round(archive.stat().st_size/1e6, 2))
os.chdir(working)
display(FileLink(archive.name))
```

This exports reports and videos, not `.pt` models/features. Preserve the full saved output separately for Square `best.pt`, compatible `last.pt`, score weights and the band. A report link is not a model backup. For an interactive run use Quick Save with output saving after completion; Save & Run All starts a separate execution from the beginning.
