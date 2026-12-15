"""Install the isolated modern Linux smoke environment, recording every step."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--environment', type=Path, default=Path.home()/'.local/share/sg-recover/venv-sim')
parser.add_argument('--report', type=Path)
args = parser.parse_args()
stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d-simulator-setup-%H%M%S-UTC')
report = args.report or root/'reports'/stamp
report.mkdir(parents=True, exist_ok=False)
print(f'Setup evidence directory: {report}', flush=True)
requirements = root/'environments'/'simulator-linux.txt'
environment = args.environment.resolve()
local_wheels = sorted((root/'.cache'/'wheels').glob('*.whl'))
manifest = dict(environment=str(environment), platform=sys.platform,
                started_utc=datetime.now(timezone.utc).isoformat(),
                requirements_sha256=hashlib.sha256(requirements.read_bytes()).hexdigest(),
                local_wheels_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in local_wheels}, steps=[])
if sys.platform != 'linux':
    raise SystemExit('Run this script in Ubuntu/WSL, not Windows Python.')
commands = [
    ('create-venv', [sys.executable, '-m', 'venv', str(environment)]),
    ('install-packages', [str(environment/'bin/python'), '-m', 'pip', '--disable-pip-version-check',
                          '--cache-dir', str(environment.parent/'pip-cache'), 'install',
                          '--timeout', '30', '--retries', '1',
                          '--find-links', str(root/'.cache'/'wheels'),
                          *map(str, local_wheels), '-r', str(requirements)])]
for name, command in commands:
    log = report/f'{name}-ext4.log'
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    manifest['steps'].append(dict(name=name, command=command, exit_code=result.returncode, log=log.name))
    (report/'setup-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if result.returncode:
        raise SystemExit(result.returncode)
freeze = subprocess.check_output([str(environment/'bin/python'), '-m', 'pip', 'list', '--format=freeze'], text=True)
(root/'environments'/'simulator-linux-resolved.txt').write_text(freeze)
(report/'resolved-packages.txt').write_text(freeze)
manifest['status'] = 'installed'
(report/'setup-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(f'Simulator environment installed: {environment}', flush=True)
