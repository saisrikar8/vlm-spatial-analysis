#!/usr/bin/env python3
"""Do continuous-value answers snap to the colorbar tick nearest the true value?

For each condition, counts answers equal to one of the five printed tick labels, compares the
chosen tick with the tick nearest the reference, and reports the matches expected if the model
chose ticks at its own overall rates independent of the image. Also saves a side-by-side
example of two actual model inputs.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CASES = ['full_low', 'full_baseline', 'full_high', 'scale_1x', 'scale_3x', 'scale_4x', 'scale_5x',
         'context_65', 'context_129', 'context_257']


def tick_index(prediction, ticks):
    """Indices of ticks whose printed label (rendered as f'{v:.3g}') or exact value equals the answer."""
    return [i for i, t in enumerate(ticks)
            if np.isclose(prediction, float(f'{t:.3g}'), rtol=1e-9, atol=0)
            or np.isclose(prediction, t, rtol=1e-6, atol=0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1/continuous-value-41529545')
    ap.add_argument('--dataset', type=Path, default=ROOT / 'experiments/continuous-value-v1')
    ap.add_argument('--out', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1')
    ap.add_argument('--example', nargs=2, default=['source03-point04', 'source03-point16'])
    args = ap.parse_args()
    entries = {e['id']: e for e in json.loads((args.dataset / 'manifest.json').read_text())['entries']}
    with open(args.run / 'answers.csv') as f:
        rows = list(csv.DictReader(f))

    report = {}
    for case in CASES:
        table = Counter()
        total = 0
        for r in rows:
            if r['case'] != case or r['valid'] != 'True':
                continue
            total += 1
            e = entries[r['id']]
            ticks = np.linspace(e['vmin'], e['vmax'], 5)
            chosen = tick_index(float(r['prediction']), ticks)
            if len(chosen):
                table[(int(np.argmin(abs(ticks - e['reference']))), int(chosen[0]))] += 1
        n = sum(table.values())
        true_margin = [sum(table[(i, j)] for j in range(5)) for i in range(5)]
        model_margin = [sum(table[(i, j)] for i in range(5)) for j in range(5)]
        report[case] = dict(
            valid=total, on_tick=n,
            picked_nearest_tick=sum(table[(i, i)] for i in range(5)),
            expected_if_independent_of_truth=round(sum(t * m for t, m in zip(true_margin, model_margin)) / n, 1),
            rows_nearest_tick_to_truth_cols_tick_chosen=[[table[(i, j)] for j in range(5)] for i in range(5)])
    (args.out / 'tick_analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    for case, v in report.items():
        print(f"{case:14s} on-tick {v['on_tick']}/{v['valid']}  nearest-tick {v['picked_nearest_tick']}"
              f"  expected if independent {v['expected_if_independent_of_truth']}")

    images = [Image.open(args.dataset / entries[f'{p}-scale_5x']['image']).convert('RGB') for p in args.example]
    w, h = images[0].size
    pair = Image.new('RGB', (2 * w + 10, h), 'white')
    for k, im in enumerate(images):
        pair.paste(im, (k * (w + 10), 0))
    pair.save(args.out / 'continuous_value_example_pair.png')


if __name__ == '__main__':
    main()
