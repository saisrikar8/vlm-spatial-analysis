"""Bar figures for the continuous-value diagnostic (docs/continuous-value-diagnostic-protocol.md).

Reads summary.json from a scored run and writes position MAE and Spearman bar charts.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INPUTS = [('full', 'Full map'), ('scale5', '5× crop'), ('patch', 'Plain patch')]
PROMPTS = [('value', 'value'), ('position', 'position'), ('steps', 'steps (Value line)')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    s = json.loads((a.run / 'summary.json').read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    x, w = np.arange(len(INPUTS)), 0.26

    fig, ax = plt.subplots(figsize=(7, 4))
    for j, (p, label) in enumerate(PROMPTS):
        ax.bar(x + (j - 1) * w, [s[f'{i}-{p}']['source_equal_position_mae'] for i, _ in INPUTS], w, label=label)
    for k, (i, _) in enumerate(INPUTS):
        c = s[f'{i}-value']['source_equal_midpoint_constant_mae']
        ax.hlines(c, k - 1.5 * w, k + 1.5 * w, colors='k', linestyles='--',
                  label='always answer 0.5' if k == 0 else None)
    ax.set_xticks(x, [l for _, l in INPUTS])
    ax.set_ylabel('Position MAE (fraction of colorbar)')
    ax.set_title('Diagnostic job 41574481: error by input and prompt (lower is better)')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'diagnostic_position_mae.{ext}', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for g, ax in enumerate(axes):
        for j, (p, label) in enumerate(PROMPTS):
            vals = []
            for i, _ in INPUTS:
                rho = list(s[f'{i}-{p}']['groups'].values())[g]['spearman']
                vals.append(np.nan if rho is None else rho)
            ax.bar(x + (j - 1) * w, vals, w, label=label)
        ax.axhline(0.5, color='k', ls='--', lw=1, label='tracking threshold 0.5')
        ax.axhline(0, color='0.5', lw=0.8)
        ax.set_xticks(x, [l for _, l in INPUTS])
        ax.set_title(f'source{g:02d}')
    axes[0].set_ylabel('Spearman (predicted vs true position)')
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle('Missing bar = constant answers (Spearman undefined)', fontsize=9)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(a.out / f'diagnostic_spearman.{ext}', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
