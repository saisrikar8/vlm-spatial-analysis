"""Plot the filled-marker run against dev2: median answer by true colorbar fifth, and group-equal MAE."""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def by_fifth(path, conditions):
    out = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['condition'] in conditions and r['predicted_position'] not in ('', 'None'):
            out[(r['condition'], min(int(float(r['reference_position']) * 5), 4))].append(float(r['predicted_position']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--dev2', type=Path, required=True, help='dev2 run directory')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    filled = ['scale5-filled-center', 'scale5-filled-inside', 'full-filled-inside']
    f = by_fifth(a.run / 'answers.csv', filled)
    d = by_fifth(a.dev2 / 'answers.csv', ['scale5-position', 'patch-position'])
    centers = (np.arange(5) + .5) / 5

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], ':', color='0.5', label='correct')
    lines = [('patch-position', d, 'patch (dev2)'), ('scale5-position', d, 'scale5, unfilled (dev2)')]
    lines += [(c, f, c) for c in filled]
    for c, src, label in lines:
        wide = dict(lw=6, alpha=.4, ms=10) if 'unfilled' in label else {}  # coincides with filled-center
        ax.plot(centers, [np.median(src[(c, k)]) for k in range(5)], marker='o', label=label, **wide)
    ax.set_xlabel('true colorbar position (fifth center)')
    ax.set_ylabel('median answered position')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'filled_answer_by_fifth.{ext}', dpi=150)
    plt.close(fig)

    s = json.loads((a.run / 'summary_vs_dev2.json').read_text())
    dv = json.loads((a.dev2 / 'summary.json').read_text())['scale5-position']
    names = ['scale5 unfilled (dev2)'] + filled
    stats = [dv] + [s[c] for c in filled]
    x = np.arange(len(names))
    mae = [v['position_mae'] for v in stats]
    err = np.array([[m - v['position_mae_ci'][0], v['position_mae_ci'][1] - m] for m, v in zip(mae, stats)]).T
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - .2, mae, .4, yerr=err, capsize=3, label='model')
    ax.bar(x + .2, [v['best_constant_mae'] for v in stats], .4, color='0.75', label='best constant (group median)')
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylabel('position MAE (group-equal)')
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'filled_position_mae.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
