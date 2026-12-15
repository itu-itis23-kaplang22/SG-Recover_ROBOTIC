"""Local project commands. Benchmark execution is gated on validated adapters."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone
import numpy as np
from .calibration import Band
from .engine import Config, Method, run_episode
from .statistics import paired, wilson, holm
from .synthetic import SyntheticEnvironment, SyntheticModels


ROOT = Path(__file__).resolve().parents[2]


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def source_hashes():
    files = list((ROOT/'src').rglob('*.py')) + list((ROOT/'configs').glob('*.json'))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}


def smoke(output, count):
    if not 1 <= count <= 1000:
        raise ValueError('Use between 1 and 1000 synthetic seeds')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    conditions = ['synthetic_nominal', 'synthetic_object_shift', 'synthetic_initial_shift',
                  'synthetic_gripper_fault', 'synthetic_persistent']
    rows = []
    band = Band(np.full(160, .1), np.ones(160), 1., .05)
    with (output/'episodes.jsonl').open('w', encoding='utf-8') as stream:
        for condition in conditions:
            for seed in range(count):
                for method in Method:
                    result = run_episode(SyntheticEnvironment(), SyntheticModels(), band,
                                         method, seed, condition, Config(budget=160))
                    row = asdict(result)
                    row.update(backend='synthetic_contract_fixture', task='synthetic')
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    rows.append(row)
    save_json(output/'manifest.json', dict(
        backend='synthetic_contract_fixture', benchmark_results=False,
        description='Software integration check only. No learned models or robot physics.',
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version, numpy=np.__version__, config=asdict(Config(budget=160)),
        seeds=list(range(count)), source_sha256=source_hashes()))
    analyze(output)
    print(f'{len(rows)} synthetic software checks saved to {output.resolve()}')


def analyze(folder):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    # Keep this fixture analyzer from accidentally publishing robot conclusions.
    if manifest.get('backend') != 'synthetic_contract_fixture' or manifest.get('benchmark_results') is not False:
        raise ValueError('This analyzer currently supports synthetic contract fixtures only')
    rows = [json.loads(line) for line in (folder/'episodes.jsonl').read_text(encoding='utf-8').splitlines()]
    groups = {}
    for row in rows:
        if row.get('backend') != manifest['backend'] or row.get('task') != 'synthetic':
            raise ValueError('Mixed or unverified experiment provenance')
        key = row['condition'], row['method']
        group = groups.setdefault(key, {})
        if row['seed'] in group:
            raise ValueError('Duplicate seed within method and condition')
        group[row['seed']] = row
    conditions = {row['condition'] for row in rows}
    expected = {(condition, method.value) for condition in conditions for method in Method}
    if not conditions or set(groups) != expected:
        raise ValueError('Every condition must contain all seven methods')
    summary = []
    for (condition, method), group in sorted(groups.items()):
        if set(group) != set(manifest['seeds']):
            raise ValueError('Missing or unexpected seed in experiment group')
        items = [group[seed] for seed in sorted(group)]
        outcomes = [item['success'] for item in items]
        latencies = [value for item in items for value in item['selection_seconds']]
        summary.append(dict(condition=condition, method=method, episodes=len(items),
                            success=float(np.mean(outcomes)), wilson95=wilson(outcomes),
                            mean_steps=float(np.mean([item['steps'] for item in items])),
                            mean_rewinds=float(np.mean([item['rewinds'] for item in items])),
                            early_abort_rate=float(np.mean([item['reason'] == 'early_abort' for item in items])),
                            selection_median_seconds=float(np.median(latencies)) if latencies else None,
                            selection_p95_seconds=float(np.quantile(latencies, .95)) if latencies else None))
    comparisons = []
    for condition in sorted({row['condition'] for row in rows}):
        for left, right in [('sg_recover', 'blind_retry'), ('sg_recover', 'random_k'),
                            ('failure_aware', 'sg_recover')]:
            a, b = groups[condition, left], groups[condition, right]
            seeds = sorted(a)
            if set(a) != set(b):
                raise ValueError('Paired comparisons require matching seeds')
            comparisons.append(dict(condition=condition, left=left, right=right,
                                    **paired([a[s]['success'] for s in seeds],
                                             [b[s]['success'] for s in seeds], bootstrap=1000)))
    for comparison, adjusted in zip(comparisons, holm([c['mcnemar_exact_p'] for c in comparisons])):
        comparison['holm_p_synthetic_family'] = adjusted
    save_json(folder/'summary.json', dict(benchmark_results=False, groups=summary, comparisons=comparisons))
    lines = ['# Synthetic software integration check', '',
             '**Not robot benchmark results.** No Can/Square physics, trained policy, logpZO or RND used.', '',
             '| Condition | Method | Checks | Fixture success | Mean steps |',
             '|---|---|---:|---:|---:|']
    lines += [f"| {s['condition']} | {s['method']} | {s['episodes']} | {s['success']:.2f} | {s['mean_steps']:.1f} |" for s in summary]
    lines += ['', 'Values exercise the software path only and cannot support research hypotheses.',
              'summary.json contains paired analysis exercised on the fixture outcomes.']
    (folder/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def doctor():
    modules = ['numpy', 'torch', 'mujoco', 'mujoco_py', 'robosuite', 'robomimic', 'hydra', 'dill', 'h5py']
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                  modules={name: importlib.util.find_spec(name) is not None for name in modules})
    if result['modules']['torch']:
        import torch
        result['torch'] = dict(version=torch.__version__, cuda=torch.cuda.is_available())
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('doctor')
    sm = sub.add_parser('smoke')
    sm.add_argument('--output', required=True)
    sm.add_argument('--seeds', type=int, default=5)
    an = sub.add_parser('analyze-synthetic')
    an.add_argument('folder')
    args = parser.parse_args()
    if args.command == 'doctor':
        doctor()
    elif args.command == 'smoke':
        smoke(args.output, args.seeds)
    else:
        analyze(args.folder)


if __name__ == '__main__':
    main()
