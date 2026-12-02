#!/usr/bin/env python3
"""Predicted vs true colorbar position, value prompt and position prompt overlaid, one panel per input.

Value-prompt answers are converted to colorbar positions with the map's colorbar limits (as in scoring).
Works on the diagnostic (job 41574481) and dev2 (job 41624999) answers.csv files.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INPUTS = {'full': 'Full map', 'scale5': '5× crop', 'patch': 'Plain patch'}
PROMPTS = [('value', 'value prompt', '#d55e00'), ('position', 'position prompt', '#0072b2')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--title', required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.answers)))
    conds = {r['condition'] for r in rows}
    inputs = [i for i in INPUTS if any(f'{i}-{p}' in conds for p, _, _ in PROMPTS)]
    fig, axes = plt.subplots(1, len(inputs), figsize=(4.2 * len(inputs), 4.4), sharey=True, squeeze=False)
    for ax, i in zip(axes[0], inputs):
        for p, label, color in PROMPTS:
            rs = [r for r in rows if r['condition'] == f'{i}-{p}' and r['valid'] == 'True' and r['predicted_position']]
            if not rs:
                continue
            n = len(rs)
            ax.scatter([float(r['reference_position']) for r in rs], [float(r['predicted_position']) for r in rs],
                       s=12 if n < 200 else 5, alpha=.6 if n < 200 else .3, color=color, label=label)
        ax.plot([0, 1], [0, 1], ':', color='gray', linewidth=1)
        ax.set(title=INPUTS[i], xlabel='true position', xlim=(-.03, 1.03), ylim=(-.03, 1.03))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
    axes[0][0].set_ylabel('predicted position')
    fig.suptitle(a.title, fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'value_vs_position_scatter.{ext}', dpi=200)
    plt.close(fig)
    print(a.out / 'value_vs_position_scatter.png')


if __name__ == '__main__':
    main()
