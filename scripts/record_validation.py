"""Persist exact test output and the latest synthetic milestone evidence."""

from datetime import datetime, timezone, timedelta
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path)
args = parser.parse_args()
stamp = datetime.now(timezone(timedelta(hours=3))).strftime('%Y-%m-%d-core-validation-%H%M%S')
report = args.output or root/'reports'/stamp
report.mkdir(parents=True, exist_ok=False)
environment = dict(os.environ, PYTHONPATH=str(root/'src'))
command = [sys.executable, '-m', 'unittest', 'discover', '-s', str(root/'tests'), '-v']
process = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True)
transcript = process.stdout+'\n'+process.stderr
transcript = transcript.replace(str(Path(tempfile.gettempdir()).resolve()), '<temporary-dir>')
transcript = transcript.replace(str(root), '<project>')
(report/'tests.log').write_text(transcript, encoding='utf-8')
latest = sorted((root/'runs').glob('synthetic-*'))[-1]
for name in ('episodes.jsonl', 'manifest.json', 'summary.json', 'report.md'):
    shutil.copy2(latest/name, report/name)
details = dict(recorded_at=datetime.now(timezone(timedelta(hours=3))).isoformat(),
               test_command=['python', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
               test_exit_code=process.returncode, synthetic_source_run=latest.name,
               benchmark_results=False,
               evidence_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in report.iterdir() if p.is_file() and p.name != 'validation.json'})
(report/'validation.json').write_text(json.dumps(details, indent=2)+'\n', encoding='utf-8')
print(process.stderr)
print(f'Evidence saved: {report}')
raise SystemExit(process.returncode)
