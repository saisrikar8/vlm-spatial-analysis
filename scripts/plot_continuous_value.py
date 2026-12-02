#!/usr/bin/env python3
"""Plot source-equal normalized MAE for the continuous-value experiment (lower is better).

These are numerical-reading errors, not the historical color-choice accuracy charts.
Error bars are descriptive 95% source-group bootstrap intervals (source groups may share products).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLOR = '#4c72b0'


def bootstrap(per_source, seed=20261118):
    values = np.array([g['normalized_mae_valid'] for g in per_source.values() if g['valid']])
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    return np.quantile(rng.choice(values, size=(10000, len(values))).mean(axis=1), [.025, .975])


def midpoint_baseline(answers):
    """Source-equal normalized MAE of always answering the colorbar midpoint (a constant, not a model)."""
    groups = {}
    for r in answers:
        if r['case'] == 'full_baseline':
            groups.setdefault(r['source_group'], []).append(abs(r['mid'] - r['reference']) / r['width'])
    return float(np.mean([np.mean(v) for v in groups.values()]))


def load_answers(run, dataset):
    entries = {e['id']: e for e in json.loads((dataset / 'manifest.json').read_text())['entries']}
    rows = []
    with open(run / 'answers.csv') as f:
        for r in csv.DictReader(f):
            e = entries[r['id']]
            width = e['vmax'] - e['vmin']
            rows.append(dict(case=r['case'], source_group=r['source_group'], reference=e['reference'],
                             width=width, mid=(e['vmin'] + e['vmax']) / 2,
                             ref_pos=(e['reference'] - e['vmin']) / width,
                             pred_pos=(float(r['prediction']) - e['vmin']) / width if r['valid'] == 'True' else None))
    return rows


def scatter(answers, out, points, groups):
    cases = [('full_baseline', 'Full map (baseline)'), ('context_65', 'Context 65 × 65'), ('scale_5x', 'Scale 5×')]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True, sharey=True)
    for ax, (case, title) in zip(axes, cases):
        rs = [r for r in answers if r['case'] == case and r['pred_pos'] is not None]
        ax.scatter([r['ref_pos'] for r in rs], [r['pred_pos'] for r in rs], s=9, alpha=0.35, color=COLOR)
        ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=1)
        ax.set(title=title, xlabel='True value (fraction of colorbar)', xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Predicted value (fraction of colorbar)')
    fig.suptitle(f'Prediction vs truth, {points} points, {groups} source groups (dashed: perfect reading)')
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(out / f'continuous_value_scatter.{ext}', dpi=200)
    plt.close(fig)
    print(out / 'continuous_value_scatter.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, default=ROOT / 'experiments/continuous-value-v1')
    ap.add_argument('--out', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1')
    args = ap.parse_args()
    summary = json.loads((args.run / 'summary.json').read_text())
    answers = load_answers(args.run, args.dataset)
    midpoint = midpoint_baseline(answers)
    points = summary['full_baseline']['n']
    groups = summary['full_baseline']['sources_total']
    comparisons = [
        ('scale', 'Target enlargement (centered 65×65 region)',
         ['scale_1x', 'scale_3x', 'scale_4x', 'scale_5x'], ['1×', '3×', '4×', '5×']),
        ('context', 'Visible map context (native position)',
         ['context_65', 'context_129', 'context_257', 'full_baseline'],
         ['65 × 65', '129 × 129', '257 × 257', 'Full map']),
        ('resolution', 'Full-map processing resolution',
         ['full_low', 'full_baseline', 'full_high'],
         ['Low\n154 tokens', 'Baseline\n616 tokens', 'High\n2,610 tokens']),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, title, keys, labels in comparisons:
        rows = [summary[k] for k in keys]
        assert all(r['n'] == points for r in rows), 'unequal denominators'
        values = [r['source_equal_normalized_mae_valid'] for r in rows]
        intervals = [bootstrap(r['per_source']) for r in rows]
        lower = [v - i[0] if i is not None else 0 for v, i in zip(values, intervals)]
        upper = [i[1] - v if i is not None else 0 for v, i in zip(values, intervals)]
        annotations = [f"{v:.3f}" + ('' if r['valid'] == r['n'] else f"\n{r['valid']}/{r['n']} valid")
                       for v, r in zip(values, rows)]
        fig, ax = plt.subplots(figsize=(6.4, 4.5))
        if name == 'scale':
            x = [1, 3, 4, 5]
            ax.errorbar(x, values, yerr=[lower, upper], fmt='o-', color=COLOR, linewidth=2, capsize=4)
            ax.set(xlabel='Scale multiple', xticks=x)
            for xi, v, u, text in zip(x, values, upper, annotations):
                ax.annotate(text, (xi, v + u), xytext=(0, 5), textcoords='offset points', ha='center')
        else:
            bars = ax.bar(labels, values, color=COLOR, width=0.6, yerr=[lower, upper], capsize=4)
            for bar, v, u, text in zip(bars, values, upper, annotations):
                ax.annotate(text, (bar.get_x() + bar.get_width() / 2, v + u),
                            xytext=(0, 4), textcoords='offset points', ha='center')
        ax.axhline(midpoint, linestyle='--', color='gray', linewidth=1,
                   label=f'Constant: always answer colorbar midpoint ({midpoint:.3f})')
        ax.legend(loc='upper left', fontsize=8, frameon=False)
        top = max([v + u for v, u in zip(values, upper)] + [midpoint])
        ax.set(title=f'{title}\n{points} points, {groups} source groups',
               ylabel='Normalized MAE (lower is better)', ylim=(0, top * 1.25))
        ax.spines[['top', 'right']].set_visible(False)
        fig.text(0.99, 0.01, 'Error bars: 95% source-group bootstrap (descriptive)',
                 ha='right', va='bottom', fontsize=7, color='gray')
        fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(args.out / f'continuous_value_{name}.{ext}', dpi=200)
        plt.close(fig)
        print(args.out / f'continuous_value_{name}.png')
    scatter(answers, args.out, points, groups)


if __name__ == '__main__':
    main()
