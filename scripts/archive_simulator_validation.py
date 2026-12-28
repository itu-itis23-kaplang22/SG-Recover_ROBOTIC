"""Preserve the first simulator milestone, including unsuccessful attempts."""

import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
output = root/'experiments/1_data/evidence'/'2026-12-15-simulator-validation'
output.mkdir(parents=True, exist_ok=False)
setup = root/'experiments/1_data/evidence'/'2026-12-15-simulator-setup'
attempts = [('attempt1-seed-api', 'simulator-20261215-attempt1'),
            ('attempt3-body-frame', 'simulator-20261215-attempt3-egl'),
            ('attempt4-site-frame', 'simulator-20261215-attempt4-site-frame')]
for destination, source in attempts:
    shutil.copytree(root/'runs'/source, output/destination)
native = output/'attempt2-native-crash'
native.mkdir()
shutil.copy2(setup/'smoke-attempt2.log', native/'stderr.log')
(native/'failure.json').write_text(json.dumps(dict(
    status='native_crash', signal='SIGSEGV', tool_exit_code=1,
    backend='osmesa', description='Shell reported segmentation fault (core dumped); no completed manifest.'), indent=2)+'\n')
for name in ('smoke-attempt1.log', 'smoke-attempt3-egl.log', 'smoke-attempt4-site-frame.log', 'linux-core-tests.log'):
    shutil.copy2(setup/name, output/name)
site = json.loads((output/'attempt4-site-frame'/'manifest.json').read_text())
body = json.loads((output/'attempt3-body-frame'/'manifest.json').read_text())
assert all(task['status'] == 'passed' and task['completed_steps'] == 100 for task in site['tasks'])
snapshot = output/'attempt4-site-frame'/'simulator_smoke-source.py'
assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == site['script_sha256']
lines = ['# Real simulator validation - December 15, 2026', '',
         '**This is a setup check, not a learned-policy benchmark. No trained policy was used.**', '',
         'Can and Square completed 100 control steps with two 84x84 cameras through EGL. '
         'After correcting the orientation frame, both tasks remained below the 1 cm hold-error threshold.', '',
         '| Task | Body-frame target: maximum drift (m) | Site-frame target: maximum drift (m) |',
         '|---|---:|---:|']
for old, new in zip(body['tasks'], site['tasks']):
    lines.append(f"| {new['task']} | {old['max_eef_drift_m']:.6e} | {new['max_eef_drift_m']:.6e} |")
lines += ['', 'These values come from ideal fixed-target simulation. They do not establish '
          'real-robot precision, task completion or an advantage for SG-Recover.', '',
          'Active renderer: Mesa llvmpipe software rendering. NVIDIA visibility in WSL '
          'does not make this a GPU-rendering result.', '',
          '## Preserved attempts', '',
          '- [Seed API mismatch](attempt1-seed-api/manifest.json): task constructors rejected the seed argument.',
          '- [OSMesa native crash](attempt2-native-crash/failure.json): SIGSEGV; the error log is retained.',
          '- [Initial EGL/body-frame run](attempt3-body-frame/report.md): cameras/physics worked, but hold drift was about 9.1 cm.',
          '- [Corrected EGL/site-frame run](attempt4-site-frame/report.md): 100 steps and the 1 cm criterion passed in both tasks.',
          '- [Linux core tests](linux-core-tests.log): the original 19 tests passed.', '',
          'The final executed source snapshot matches its manifest SHA-256. The body-frame '
          'run is a diagnostic attempt, not a recovery-algorithm ablation.', '',
          '## Pending work', '',
          'Demonstration data, legacy/modern equivalence, real model adapters, CUDA training, '
          'calibration and paired main evaluation are not complete.']
(output/'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
hashes = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in output.rglob('*') if p.is_file()}
(output/'evidence-sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
print(f'Simulator milestone archived: {output}, {len(hashes)} evidence files')
