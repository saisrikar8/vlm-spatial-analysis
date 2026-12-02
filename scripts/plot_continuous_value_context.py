"""Plot the context-removal run against the filled crop: median answer by true colorbar fifth, and MAE."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_continuous_value_filled import by_fifth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--filled', type=Path, required=True, help='filled run directory')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    ctx = ['scale5-isolated', 'scale5-uniform', 'patch-target']
    c = by_fifth(a.run / 'answers.csv', ctx)
    f = by_fifth(a.filled / 'answers.csv', ['scale5-filled-center'])
    centers = (np.arange(5) + .5) / 5

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], ':', color='0.5', label='correct')
    for cond, src in [('scale5-filled-center', f)] + [(k, c) for k in ctx]:
        ax.plot(centers, [np.median(src[(cond, k)]) for k in range(5)], marker='o', label=cond)
    ax.set_xlabel('true colorbar position (fifth center)')
    ax.set_ylabel('median answered position')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'context_answer_by_fifth.{ext}', dpi=150)
    plt.close(fig)

    s = json.loads((a.run / 'summary_vs_filled.json').read_text())
    fv = json.loads((a.filled / 'summary_vs_dev2.json').read_text())['scale5-filled-center']
    names = ['scale5-filled-center'] + ctx
    stats = [fv] + [s[k] for k in ctx]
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
        fig.savefig(a.out / f'context_position_mae.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
