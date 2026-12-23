"""Judge a short T4 smoke run: replay, memory, checkpoint reloading and live tests."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def assess(root, gpu_gib, planned_hours):
    """``first`` trained and saved; ``resumed`` must have continued from first's last.pt."""
    replay = read(root/'replay/summary.json'); first, resumed = (read(root/name/'summary.json') for name in ('first', 'resumed'))
    saved = read(root/'first/can/checkpoints.json').get('last', {})
    table = root/'first/can/training.csv'
    rows = list(csv.DictReader(table.open())) if table.is_file() else []
    episodes = [read(p) for name in ('first', 'resumed') for p in sorted((root/name/'can/live').glob('*/seed-*.json'))]
    peak = max((float(r['peak_gpu_gib']) for r in rows), default=None)
    speed = sorted(float(r['samples_per_second']) for r in rows)[len(rows)//2] if rows else None
    checks = dict(
        replay=replay.get('verdict') == 'simulator_usable',
        training=first.get('status') == 'completed_stage' and first.get('applied_updates', 0) > 0,
        memory=peak is not None and peak < .9*gpu_gib,
        checkpoint_reload=(resumed.get('status') == 'completed_stage' and bool(saved)
                           and resumed.get('resumed_optimizer') is True
                           and resumed.get('parent_step') == saved.get('step') == first.get('final_step')
                           and resumed.get('identity', {}).get('parent_checkpoint_sha256') == saved.get('sha256')),
        live_tests=bool(episodes) and all(e.get('status') == 'completed' for e in episodes)
                   and not first.get('evaluator_failure') and not resumed.get('evaluator_failure'))
    return dict(kind='fast_can_smoke_test', passed=all(checks.values()), checks=checks,
        replay={k: replay.get(k) for k in ('verdict', 'valid', 'successes', 'replays')},
        peak_gpu_gib=peak, gpu_gib=gpu_gib, median_samples_per_second=speed,
        passes_over_data_in_planned_run=speed*3600*planned_hours/first['fit_windows'] if speed and first.get('fit_windows') else None,
        applied_updates=first.get('applied_updates'), skipped_updates=first.get('skipped_updates'),
        checkpoint_save_seconds=saved.get('save_seconds'),
        mean_live_episode_seconds=sum(e.get('wall_seconds', 0) for e in episodes)/len(episodes) if episodes else None,
        live_episodes=len(episodes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu-gib', type=float, required=True)
    parser.add_argument('--planned-hours', type=float, default=8.)
    args = parser.parse_args()
    result = assess(args.root, args.gpu_gib, args.planned_hours)
    (args.root/'smoke.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2)); print('SMOKE TEST', 'PASSED' if result['passed'] else 'NOT PASSED', flush=True)


if __name__ == '__main__':
    main()
