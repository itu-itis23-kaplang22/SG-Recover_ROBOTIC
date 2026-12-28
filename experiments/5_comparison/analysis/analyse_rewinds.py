"""Facts about alarms and rewinds from notebook-20 report ZIPs (the ZIPs are too large for Git).

    python experiments/5_comparison/analysis/analyse_rewinds.py RUN.zip [RUN.zip ...]
"""
import collections
import json
import sys
from zipfile import ZipFile

import numpy as np

RECOVERY = ('blind_retry', 'random_k', 'sg_recover', 'failure_aware', 'early_abort')


def episodes(paths):
    seen = set()
    for path in paths:
        archive = ZipFile(path); mode = json.loads(archive.read('comparison-protocol.json'))['mode']
        for name in sorted(n for n in archive.namelist() if n.endswith('/episode.json') and 'previous-attempts' not in n):
            row = json.loads(archive.read(name)); key = mode, row['condition'], row['method'], row['seed']
            if row['status'] != 'completed' or key in seen: continue
            seen.add(key)
            events = json.loads(archive.read(name.replace('episode.json', 'engine-result.json')))['events']
            steps = [json.loads(l) for l in archive.read(name.replace('episode.json', 'physical-steps.jsonl')).decode().splitlines()]
            yield mode, row, events, steps


def main(paths):
    after = collections.defaultdict(collections.Counter); outcome = collections.defaultdict(collections.Counter)
    error = collections.defaultdict(list); first = collections.defaultdict(list); reasons = collections.defaultdict(collections.Counter)
    for mode, row, events, steps in episodes(paths):
        monitor = [e for e in events if e['kind'] == 'monitor']; condition = row['condition']
        high = [e['step'] for e in monitor if e['high']]
        if row['method'] == 'policy': first[mode, condition, 'success' if row['success'] else 'failure'].append(high[0] if high else None)
        if row['method'] == 'policy' or row['method'] == 'detect_stop': continue
        reasons[mode, condition][row['reason']] += 1
        if row['rewinds']: outcome[mode, condition]['success' if row['success'] else 'failure'] += 1
        for event in (e for e in events if e['kind'] == 'rewind'):
            checks = [e for e in monitor if e['step'] > event['step']][:2]; last = event['step']+30
            if last > len(steps) or len(checks) < 2: continue
            state = steps[last-1]; saved = steps[last-1]['action'][:3]
            width = abs(np.subtract(*state['gripper_joint_positions']))
            grip = 'holding the can' if state['grasped'] else 'closed and empty' if width < .03 else 'open'
            after[mode][grip, 'alarm still on' if checks[1]['high'] else 'alarm cleared'] += 1
            error[mode].append(1000*np.linalg.norm(np.subtract(state['eef_position'], saved)))
    for mode in after:
        print(f'\n== {mode}: gripper after a rewind, second check'); [print('  ', *k, v) for k, v in sorted(after[mode].items())]
        print('   arm error after the rewind, mm: median %.0f, 90%% below %.0f' % (np.median(error[mode]), np.quantile(error[mode], .9)))
    print('\n== episodes with a rewind'); [print('  ', *k, dict(v)) for k, v in sorted(outcome.items())]
    print('\n== how recovery episodes ended'); [print('  ', *k, dict(v)) for k, v in sorted(reasons.items())]
    print('\n== policy only: runs with a high score, median step of the first one')
    for k, v in sorted(first.items()):
        hit = [x for x in v if x is not None]; print('  ', *k, f'{len(hit)}/{len(v)}', np.median(hit) if hit else '-')


if __name__ == '__main__': main(sys.argv[1:])
