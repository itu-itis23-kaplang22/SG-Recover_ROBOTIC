"""Build a portable source snapshot without environments or Git internals."""

import hashlib
import json
from pathlib import Path
import zipfile


root = Path(__file__).resolve().parents[1]
output = root.parent/'output'/'project'
output.mkdir(parents=True, exist_ok=True)
archive_path = output/'SG-Recover-source.zip'
files = []
for name in ('README.md', 'PROJECT_PLAN.md', 'STATUS.md', 'CONTRIBUTING.md', 'CHANGELOG.md', 'pyproject.toml', '.gitignore', '.gitattributes'):
    files.append(root/name)
for directory in ('src', 'tests', 'configs', 'docs', 'scripts', 'vendor', 'reports', '.github', 'environments', 'notebooks'):
    files.extend(path for path in (root/directory).rglob('*')
                 if path.is_file() and not {'.git', '__pycache__'}.intersection(path.relative_to(root).parts))
files.extend(path for path in (root/'source').glob('*')
             if path.is_file() and path.suffix != '.zip')
synthetic_runs = sorted((root/'runs').glob('synthetic-*'))
if synthetic_runs:
    files.extend(path for path in synthetic_runs[-1].iterdir() if path.is_file())
with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(root))
    archive.writestr('SOURCE_MANIFEST.json', json.dumps({
        'description': 'Source snapshot; synthetic outputs only, no robot benchmark results',
        'upstream_commit': 'b758e55f7c0c988188f2e4876ffc03ae8a3c30ed',
        'files_sha256': {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
    }, indent=2))
print(f'{archive_path}: {len(files)} files, {archive_path.stat().st_size} bytes')
