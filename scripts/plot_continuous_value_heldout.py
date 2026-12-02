"""Plot the frozen held-out run: median answer by true colorbar fifth, and MAE against the best constant."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_continuous_value_filled import by_fifth

CONDITIONS = ['scale5-position', 'full-position', 'patch-target']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    f = by_fifth(a.run / 'answers.csv', CONDITIONS)
    centers = (np.arange(5) + .5) / 5

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], ':', color='0.5', label='correct')
    for c in CONDITIONS:
        ax.plot(centers, [np.median(f[(c, k)]) for k in range(5)], marker='o', label=c)
    ax.set_xlabel('true colorbar position (fifth center)')
    ax.set_ylabel('median answered position')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'heldout_answer_by_fifth.{ext}', dpi=150)
    plt.close(fig)

    s = json.loads((a.run / 'summary.json').read_text())
    x = np.arange(len(CONDITIONS))
    mae = [s[c]['position_mae'] for c in CONDITIONS]
    err = np.array([[m - s[c]['position_mae_ci'][0], s[c]['position_mae_ci'][1] - m] for m, c in zip(mae, CONDITIONS)]).T
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - .2, mae, .4, yerr=err, capsize=3, label='model')
    ax.bar(x + .2, [s[c]['best_constant_mae'] for c in CONDITIONS], .4, color='0.75', label='best constant (group median)')
    ax.set_xticks(x, CONDITIONS, fontsize=8)
    ax.set_ylabel('position MAE (group-equal)')
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'heldout_position_mae.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
