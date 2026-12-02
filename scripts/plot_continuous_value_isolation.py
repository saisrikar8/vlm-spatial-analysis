#!/usr/bin/env python3
"""Simple graphs for the isolation test (docs/continuous-value-isolation-protocol.md).

1. isolation_mae: MAE per image, one line per prompt (a prompt has points only on the images it was asked on),
   with the best-constant line.
2. isolation_pairs: paired MAE change for each pre-listed comparison, with its group bootstrap interval.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IMAGES = ['square', 'square-rings', 'disk', 'disk-rings', 'crop-rings', 'crop']
LABELS = ['plain\nsquare', 'square\n+ rings', 'small\ndisk', 'disk\n+ rings', 'real crop\n+ rings', 'real crop\nno rings']
PROMPTS = {'middle': ('"middle of the area" (neutral)', '#0072B2'),
           'patch': ('"large plain square"', '#E69F00'),
           'center': ('"center of the red marker"', '#D55E00')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True, help='directory with summary.json')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    s = json.loads((a.run / 'summary.json').read_text())
    c = s['conditions']
    a.out.mkdir(parents=True, exist_ok=True)
    n = next(iter(c.values()))['n']

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for p, (label, color) in PROMPTS.items():
        xs = [i for i, im in enumerate(IMAGES) if f'{im}@{p}' in c]
        ax.plot(xs, [c[f'{IMAGES[i]}@{p}']['position_mae'] for i in xs], 'o-', color=color, label=label,
                linewidth=2, markersize=7)
    ax.axhline(next(iter(c.values()))['best_constant_mae'], linestyle='--', color='gray', linewidth=1,
               label='best constant answer')
    ax.set_xticks(range(len(IMAGES)))
    ax.set_xticklabels(LABELS)
    ax.set(title=f'Isolation test ({n} points, 41 source groups)', ylabel='MAE in colorbar position (lower is better)',
           ylim=(0, 0.45))
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'isolation_mae.{ext}', dpi=200)
    plt.close(fig)

    pairs = s['pairs']
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = list(range(len(pairs)))[::-1]
    # Rows where both sides use the neutral prompt: it answered 0.5 almost always (see README), so they show nothing.
    neutral = [p['a'].endswith('@middle') and p['b'].endswith('@middle') for p in pairs]
    for yi, p, nz in zip(y, pairs, neutral):
        lo, hi = p['mae_change_ci']
        color = '#AAAAAA' if nz else 'black'
        ax.plot([lo, hi], [yi, yi], color=color, linewidth=1.5)
        ax.plot(p['mae_change'], yi, 'o', color=color)
    ax.axvline(0, color='gray', linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([p['isolates'] for p in pairs], fontsize=9)
    for lab, nz in zip(ax.get_yticklabels(), neutral):
        lab.set_color('#AAAAAA' if nz else 'black')
    ax.set(xlabel='Change in MAE (positive = worse after the change)\n'
                  'gray: neutral prompt on both sides (it answered 0.5 almost always)',
           title='What each change does')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'isolation_pairs.{ext}', dpi=200)
    plt.close(fig)
    print(a.out / 'isolation_mae.png', a.out / 'isolation_pairs.png')


if __name__ == '__main__':
    main()
