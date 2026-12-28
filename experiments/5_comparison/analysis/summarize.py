"""Rebuild the main tables and figures from results/episodes.csv.

    python experiments/5_comparison/analysis/summarize.py             # print the tables
    python experiments/5_comparison/analysis/summarize.py --figures   # also write the PNGs in assets/

Only starts that every method completed in every condition are used.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'src'))
from sg_recover.statistics import holm, paired, wilson

METHODS = dict(policy='Policy only', detect_stop='Detect and stop', blind_retry='Blind retry', random_k='Random-K',
               sg_recover='SG-Recover', failure_aware='Failure-aware', early_abort='Early abort')
CONDITIONS = dict(nominal='No change', object_displacement='Can moves', initial_pose_shift='Different start',
                  gripper_open='Gripper opens', camera_shift='Camera higher')
PRIMARY = (('sg_recover', 'blind_retry'), ('sg_recover', 'random_k'), ('failure_aware', 'sg_recover'))
FOLLOWUP = ('blind_retry', 'random_k', 'sg_recover', 'failure_aware')


def load(mode):
    with open(HERE.parent/'results/episodes.csv', encoding='utf-8', newline='') as file:
        return {(r['condition'], r['method'], int(r['seed'])): r['success'] == 'True'
                for r in csv.DictReader(file) if r['mode'] == mode and r['status'] == 'completed'}


def complete_starts(outcomes, methods, conditions):
    return sorted(s for s in {key[2] for key in outcomes}
                  if all((c, m, s) in outcomes for c in conditions for m in methods))


def tables():
    main = load('main'); starts = complete_starts(main, METHODS, CONDITIONS)
    success = {(m, c): [main[c, m, s] for s in starts] for m in METHODS for c in CONDITIONS}
    print(f'Main comparison: {len(starts)} complete starts\n\n| Method | '+' | '.join(CONDITIONS.values())+' |\n'+'|---'*6+'|')
    for m, name in METHODS.items():
        cells = []
        for c in CONDITIONS:
            low, high = wilson(success[m, c]); cells.append(f'{sum(success[m, c])} [{100*low:.0f}, {100*high:.0f}]')
        print(f'| {name} | '+' | '.join(cells)+' |')
    rows = [(c, a, b, paired(success[a, c], success[b, c])) for c in list(CONDITIONS)[1:] for a, b in PRIMARY]
    adjusted = holm([r[3]['mcnemar_exact_p'] for r in rows])
    print('\nPlanned tests\n\n| Condition | Contrast | Won/lost | p | Holm p |\n|---|---|---|---|---|')
    for (c, a, b, r), p in zip(rows, adjusted):
        print(f"| {CONDITIONS[c]} | {METHODS[a]} vs {METHODS[b]} | {r['wins']}/{r['losses']} | {r['mcnemar_exact_p']:.3f} | {p:.3f} |")
    follow = load('followup'); some = ('object_displacement', 'gripper_open', 'nominal')
    later = complete_starts(follow, FOLLOWUP, some)
    print(f'\nFollow-up, {len(later)} starts: successes with the original rewind -> with the empty gripper opened\n')
    print('| Method | '+' | '.join(CONDITIONS[c] for c in some)+' |\n|---|---|---|---|')
    for m in FOLLOWUP:
        print(f'| {METHODS[m]} | '+' | '.join(f'{sum(main[c, m, s] for s in later)} -> {sum(follow[c, m, s] for s in later)}' for c in some)+' |')
    return success


def figures(success):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, muted, grid, blue, orange = '#1F2D3A', '#5F6F7A', '#E3E8EB', '#1470AF', '#C2571A'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': muted, 'xtick.color': muted, 'ytick.color': muted,
                         'axes.edgecolor': '#B9C3CA', 'axes.spines.top': False, 'axes.spines.right': False})
    values = [[sum(success[m, c]) for c in CONDITIONS] for m in METHODS]
    figure, axis = plt.subplots(figsize=(8, 3.7))
    axis.imshow(values, cmap=LinearSegmentedColormap.from_list('b', ['#F2F7FB', '#8DBBDD', blue]), vmin=0, vmax=40, aspect='auto')
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            axis.text(j, i, value, ha='center', va='center', fontsize=12, color='white' if value > 26 else ink)
    axis.set_xticks(range(5), CONDITIONS.values()); axis.set_yticks(range(7), METHODS.values()); axis.xaxis.tick_top()
    axis.set_xticks([.5, 1.5, 2.5, 3.5], minor=True); axis.set_yticks([i+.5 for i in range(6)], minor=True)
    axis.grid(which='minor', color='white', lw=2); axis.tick_params(which='both', length=0, colors=ink)
    for side in axis.spines.values(): side.set_visible(False)
    figure.savefig(ROOT/'assets/results.png', dpi=170, bbox_inches='tight'); plt.close(figure)

    trace = json.loads((HERE.parent/'results/example-trace.json').read_text())
    figure, axis = plt.subplots(figsize=(8, 3.3))
    axis.axvspan(88, 118, color=orange, alpha=.13, lw=0); axis.axvspan(118, 158, color=blue, alpha=.09, lw=0)
    for part in ([r for r in trace['monitor'] if r[0] <= 88], [r for r in trace['monitor'] if r[0] > 88]):
        axis.plot([r[0] for r in part], [r[2] for r in part], '--', color=muted, lw=1.4)
        axis.plot([r[0] for r in part], [r[1] for r in part], '-o', color=blue, lw=2, ms=4.5)
    axis.plot(88, next(r[1] for r in trace['monitor'] if r[0] == 88), 'o', color=orange, ms=9)
    axis.annotate('can moved\n4 cm', (24, 116), (24, 28), ha='center', arrowprops=dict(arrowstyle='-', color=muted))
    axis.text(86, 252, 'ALARM (step 88)', ha='right', weight='bold'); axis.plot([88, 88], [208, 250], color=orange, lw=1)
    axis.text(103, 20, 'arm goes\nback', ha='center'); axis.text(138, 20, '8 candidates\nper decision', ha='center')
    axis.text(202, 14, 'SUCCESS\n(step 202)', ha='right', weight='bold'); axis.text(180, 227, 'threshold', color=muted); axis.text(148, 134, 'alarm score')
    axis.set(xlabel='control step (20 steps = 1 second)', ylabel='logpZO alarm score', xlim=(-3, 206), ylim=(0, 272)); axis.grid(axis='y', color=grid); axis.set_axisbelow(True)
    figure.savefig(ROOT/'assets/example-trace.png', dpi=170, bbox_inches='tight'); plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--figures', action='store_true')
    arguments = parser.parse_args(); result = tables()
    if arguments.figures: figures(result)
