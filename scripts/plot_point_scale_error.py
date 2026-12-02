#!/usr/bin/env python3
"""Absolute error for ONE point as the crop zoom increases (v1 value prompt), no averaging.

Optionally adds the diagnostic's 5x position-prompt answer for the same point, converted to the map's units.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FACTORS = {
    # name: (x-axis label, [(x, tick label, v1 case)], diagnostic condition for the position prompt, x of that marker)
    'scale': ('Scale multiple', [(1, '1', 'scale_1x'), (3, '3', 'scale_3x'), (4, '4', 'scale_4x'), (5, '5', 'scale_5x')],
              'scale5-position', 5),
    'context': ('Visible area around the target (pixels)',
                [(0, '65 × 65', 'context_65'), (1, '129 × 129', 'context_129'), (2, '257 × 257', 'context_257'),
                 (3, 'Full map', 'full_baseline')], 'full-position', 3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', required=True, help='e.g. source00-point00')
    ap.add_argument('--factor', choices=list(FACTORS), default='scale')
    ap.add_argument('--answers', type=Path, nargs='+', required=True, help='v1 answers.csv file(s): pilot and/or evaluation')
    ap.add_argument('--diagnostic', type=Path, help='diagnostic answers.csv (adds the 5x position-prompt answer)')
    ap.add_argument('--dataset', type=Path, default=ROOT / 'experiments/continuous-value-v1')
    ap.add_argument('--out', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1')
    a = ap.parse_args()
    e = next(x for x in json.loads((a.dataset / 'manifest.json').read_text())['entries'] if x['point_id'] == a.point)
    truth, lo, hi, units = e['reference'], e['vmin'], e['vmax'], e['units']
    rows = {r['case']: r for f in a.answers for r in csv.DictReader(open(f)) if r['point_id'] == a.point}
    xlabel, levels, diag_cond, diag_x = FACTORS[a.factor]
    x = [s for s, _, _ in levels]
    pred = [float(rows[c]['prediction']) for _, _, c in levels]
    err = [abs(p - truth) for p in pred]

    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.plot(x, err, 'o-', color='#4c72b0', linewidth=2.5, markersize=8, label='value prompt (v1)')
    for xi, ei, p in zip(x, err, pred):
        ax.annotate(f'{ei:.2f}\n(said {p:g})', (xi, ei), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
    if a.diagnostic:
        d = next(r for r in csv.DictReader(open(a.diagnostic)) if r['id'] == f'{a.point}-{diag_cond}')
        pv = lo + float(d['predicted_position']) * (hi - lo)
        err.append(abs(pv - truth))
        ax.plot([diag_x], [abs(pv - truth)], 's', color='#d55e00', markersize=8, label='position prompt (diagnostic)')
        ax.annotate(f'{abs(pv - truth):.2f}\n(said {float(d["predicted_position"]):g} → {pv:.2f})', (diag_x, abs(pv - truth)),
                    xytext=(-12, 8 if abs(pv - truth) < max(err) / 2 else -4), textcoords='offset points', ha='right',
                    va='bottom' if abs(pv - truth) < max(err) / 2 else 'top', fontsize=9, color='#d55e00')
    ax.set(title=f'{a.point}: true value {truth:.3g} {units}', xlabel=xlabel,
           ylabel=f'Absolute error ({units})', xticks=x, ylim=(0, 1.25 * max(err + [(hi - lo) / 4])))
    ax.set_xticklabels([t for _, t, _ in levels])
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.15))
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'point_{a.point}_{a.factor}_error.{ext}', dpi=200)
    plt.close(fig)
    print(a.out / f'point_{a.point}_{a.factor}_error.png', list(zip(x, pred, err)))


if __name__ == '__main__':
    main()
