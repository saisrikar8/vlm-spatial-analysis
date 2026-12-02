"""Plot continuous-value dev2: group-equal MAE vs constants, and median answer by true colorbar fifth."""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CONDITIONS = ['full-value', 'full-position', 'scale5-value', 'scale5-position', 'patch-position']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    s = json.loads((a.run / 'summary.json').read_text())
    a.out.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(CONDITIONS))
    mae = [s[c]['position_mae'] for c in CONDITIONS]
    err = np.array([[m - s[c]['position_mae_ci'][0], s[c]['position_mae_ci'][1] - m] for c, m in zip(CONDITIONS, mae)]).T
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - .2, mae, .4, yerr=err, capsize=3, label='model')
    ax.bar(x + .2, [s[c]['best_constant_mae'] for c in CONDITIONS], .4, color='0.75', label='best constant (group median)')
    ax.set_xticks(x, CONDITIONS)
    ax.set_ylabel('position MAE (group-equal)')
    ax.set_title('Dev set 2: 41 source groups, 163 maps')
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'dev2_position_mae.{ext}', dpi=150)
    plt.close(fig)

    by = collections.defaultdict(list)
    for r in csv.DictReader(open(a.run / 'answers.csv')):
        if r['predicted_position'] not in ('', 'None'):
            by[(r['condition'], min(int(float(r['reference_position']) * 5), 4))].append(float(r['predicted_position']))
    centers = (np.arange(5) + .5) / 5
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], ':', color='0.5', label='correct')
    for c in ['patch-position', 'scale5-position', 'full-position']:
        ax.plot(centers, [np.median(by[(c, k)]) for k in range(5)], marker='o', label=c)
    ax.set_xlabel('true colorbar position (fifth center)')
    ax.set_ylabel('median answered position')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'dev2_answer_by_fifth.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
