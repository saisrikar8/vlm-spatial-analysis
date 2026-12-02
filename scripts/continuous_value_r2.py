#!/usr/bin/env python3
"""R² of predicted vs true colorbar position, per condition (exploratory, added after the runs).

Two numbers per condition, pooled over all valid points:
- r2_identity: 1 - SS_res / SS_tot with residuals from the identity line (prediction = truth).
  1 is perfect; 0 equals always answering the mean true position; negative is worse than that.
- r2_pearson: squared Pearson correlation. Says how linear the relation is, ignoring bias and scale
  (answers squeezed toward the middle can still score high here).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(answers, manifest=None):
    entries = {}
    if manifest:
        entries = {e['id']: e for e in json.loads(Path(manifest).read_text())['entries']}
    out = defaultdict(lambda: ([], []))
    for r in csv.DictReader(open(answers)):
        if r.get('valid') != 'True':
            continue
        cond = r.get('condition') or r['case']
        if r.get('predicted_position'):
            t, p = float(r['reference_position']), float(r['predicted_position'])
        else:
            e = entries[r['id']]
            w = e['vmax'] - e['vmin']
            t, p = (e['reference'] - e['vmin']) / w, (float(r['prediction']) - e['vmin']) / w
        out[cond][0].append(t)
        out[cond][1].append(p)
    return out


def r2(t, p):
    t, p = np.asarray(t), np.asarray(p)
    ss_tot = ((t - t.mean()) ** 2).sum()
    pearson = np.corrcoef(t, p)[0, 1] ** 2 if p.std() > 0 else 0.0
    return dict(n=len(t), r2_identity=float(1 - ((p - t) ** 2).sum() / ss_tot), r2_pearson=float(pearson))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, help='needed when answers.csv has no predicted_position (v1)')
    ap.add_argument('--out', type=Path, help='write r2.json here (default: next to answers.csv)')
    a = ap.parse_args()
    res = {c: r2(*v) for c, v in sorted(load(a.answers, a.manifest).items())}
    (a.out or a.answers.with_name('r2.json')).write_text(json.dumps(res, indent=1) + '\n')
    for c, s in res.items():
        print(f"{c:24s} n={s['n']:5d}  R² (vs identity) {s['r2_identity']:+.2f}   r² (Pearson) {s['r2_pearson']:.2f}")


if __name__ == '__main__':
    main()
