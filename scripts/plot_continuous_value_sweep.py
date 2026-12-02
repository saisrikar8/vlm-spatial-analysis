#!/usr/bin/env python3
"""Simple line graphs for the continuous-value sweep (docs/continuous-value-sweep-protocol.md).

One figure per factor and metric: x = level, one line per prompt.
  MAE   (lower is better) with the best-constant line (each map's median true position)
  R²    against the identity line (0 = as good as always answering the mean; negative = worse)
  tick  share of answers that equal a printed tick label
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROMPTS = {'value': ('value (v1 prompt)', '#E69F00'),
           'value_exact': ('value, "don\'t use tick labels"', '#009E73'),
           'position': ('colorbar position', '#0072B2')}
FACTORS = {
    'zoom': ('Target enlargement (5 ticks)', 'Zoom of the 65 × 65 window around the target', None),
    'context': ('Visible map context (5 ticks)', 'Visible window around the target (pixels)', None),
    'resolution': ('Full-map resolution (5 ticks)', 'Visual tokens', [80, 160, 320, 616, 1280, 2560]),
    'ticks_full': ('Colorbar tick count, full map', 'Number of colorbar ticks', None),
    'ticks_zoom5': ('Colorbar tick count, 5× crop', 'Number of colorbar ticks', None),
}
METRICS = {
    'mae': ('position_mae', 'MAE in colorbar position (lower is better)', (0, 0.45)),
    'r2': ('r2_identity', 'R² vs identity line (higher is better)', None),
    'tick': ('on_tick_share', 'Share of answers equal to a tick label', (0, 1.02)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True, help='directory with summary.json')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    summary = json.loads((a.run / 'summary.json').read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    for factor, (title, xlabel, xnum) in FACTORS.items():
        levels = list(summary[factor])
        x = xnum or list(range(len(levels)))
        n = summary[factor][levels[0]]['position']['n']
        for metric, (key, ylabel, ylim) in METRICS.items():
            fig, ax = plt.subplots(figsize=(6.4, 4.5))
            for p, (label, color) in PROMPTS.items():
                ax.plot(x, [summary[factor][lv][p][key] for lv in levels], 'o-', color=color, label=label,
                        linewidth=2, markersize=6)
            if metric == 'mae':
                best = {round(summary[factor][lv]['position']['best_constant_mae'], 12) for lv in levels}
                assert len(best) == 1  # same points at every level
                ax.axhline(best.pop(), linestyle='--', color='gray', linewidth=1, label='best constant answer')
            if metric == 'r2':
                ax.axhline(0, linestyle='--', color='gray', linewidth=1, label='always answer the mean')
            if xnum:
                ax.set_xscale('log')
                ax.minorticks_off()
            ax.set_xticks(x)
            ax.set_xticklabels([lv.replace('tok', '').replace('native', '616') if factor == 'resolution'
                                else ('Full map' if lv == 'full' else lv) for lv in levels])
            ax.set(title=f'{title} ({n} points, 41 maps)', xlabel=xlabel, ylabel=ylabel)
            if ylim:
                ax.set_ylim(*ylim)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9)
            fig.tight_layout()
            for ext in ('png', 'svg'):
                fig.savefig(a.out / f'sweep_{factor}_{metric}.{ext}', dpi=200)
            plt.close(fig)
            print(a.out / f'sweep_{factor}_{metric}.png')


if __name__ == '__main__':
    main()
