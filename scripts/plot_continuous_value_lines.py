#!/usr/bin/env python3
"""Line charts of normalized MAE vs target enlargement and vs full-map resolution (continuous-value v1).

Lower is better. The dashed line is a constant answer (always the colorbar midpoint), not a model.
Same numbers as plot_continuous_value.py, drawn as simple labeled lines.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_continuous_value import ROOT, COLOR, load_answers, midpoint_baseline

CHARTS = [
    ('scale', 'Target enlargement', 'Scale multiple', [1, 3, 4, 5], ['scale_1x', 'scale_3x', 'scale_4x', 'scale_5x']),
    ('resolution', 'Full-map resolution', 'Visual tokens', [154, 616, 2610], ['full_low', 'full_baseline', 'full_high']),
    ('context', 'Visible map context', 'Visible area around the target (pixels, native position)', [0, 1, 2, 3],
     ['context_65', 'context_129', 'context_257', 'full_baseline']),
]
TICK_LABELS = {'context': ['65 × 65', '129 × 129', '257 × 257', 'Full map']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, default=ROOT / 'experiments/continuous-value-v1')
    ap.add_argument('--out', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1')
    a = ap.parse_args()
    summary = json.loads((a.run / 'summary.json').read_text())
    midpoint = midpoint_baseline(load_answers(a.run, a.dataset))
    for name, title, xlabel, x, keys in CHARTS:
        rows = [summary[k] for k in keys]
        n = rows[0]['n']
        assert all(r['n'] == n and r['valid'] == n for r in rows)
        y = [r['source_equal_normalized_mae_valid'] for r in rows]
        fig, ax = plt.subplots(figsize=(6.4, 4.5))
        ax.plot(x, y, 'o-', color=COLOR, linewidth=2.5, markersize=8)
        for xi, yi in zip(x, y):
            ax.annotate(f'{yi:.3f}', (xi, yi), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=11)
        ax.axhline(midpoint, linestyle='--', color='gray', linewidth=1)
        ax.annotate(f'always answer colorbar midpoint ({midpoint:.3f})', (x[-1], midpoint), xytext=(0, -14),
                    textcoords='offset points', ha='right', fontsize=8, color='gray')
        ax.set(title=f'{title} ({n} points, {rows[0]["sources_total"]} maps)', xlabel=xlabel, xticks=x,
               ylabel='Normalized MAE (lower is better)', ylim=(0, 0.5))
        if name in TICK_LABELS:
            ax.set_xticklabels(TICK_LABELS[name])
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(a.out / f'continuous_value_{name}_line.{ext}', dpi=200)
        plt.close(fig)
        print(a.out / f'continuous_value_{name}_line.png')


if __name__ == '__main__':
    main()
