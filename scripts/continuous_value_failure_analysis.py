#!/usr/bin/env python3
"""Exploratory (post hoc) breakdown of how continuous-value v1 failed. Not part of the frozen protocol.

For each condition: which answers the model gives (tick labels by index, off-tick), how many distinct
answers per map, whether answers rank with the truth within a map, whether the map's typical answer
follows the map's typical true value, systematic bias, and agreement with other conditions.
Reference errors: always the colorbar midpoint, each map's median true value (best constant), and
the tick label nearest the truth (what perfect tick-picking would score). All errors are fractions
of the colorbar range, averaged within each map and then equally across maps.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from continuous_value_tick_analysis import CASES, tick_index

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'full_low': 'full 154', 'full_baseline': 'full 616', 'full_high': 'full 2,610', 'scale_1x': 'crop 1×',
          'scale_3x': 'crop 3×', 'scale_4x': 'crop 4×', 'scale_5x': 'crop 5×', 'context_65': 'context 65',
          'context_129': 'context 129', 'context_257': 'context 257'}


def ranks(x):
    x = np.asarray(x, float)
    order = x.argsort(kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def group_mean(rows, f):
    g = defaultdict(list)
    for r in rows:
        g[r['group']].append(f(r))
    return float(np.mean([np.mean(v) for v in g.values()]))


def load(run, dataset):
    entries = {e['id']: e for e in json.loads((dataset / 'manifest.json').read_text())['entries']}
    rows = []
    for r in csv.DictReader(open(run / 'answers.csv')):
        e = entries[r['id']]
        assert e['split'] == 'test' and r['valid'] == 'True'
        lo, hi = e['vmin'], e['vmax']
        ticks = np.linspace(lo, hi, 5)
        pred = float(r['prediction'])
        hit = tick_index(pred, ticks)
        rows.append(dict(case=r['case'], point=r['point_id'], group=r['source_group'], pred=pred,
                         t=(e['reference'] - lo) / (hi - lo), p=(pred - lo) / (hi - lo),
                         tick=hit[0] if hit else None, nearest=int(np.argmin(abs(ticks - e['reference'])))))
    return rows


def analyse(rows):
    by_case = {c: [r for r in rows if r['case'] == c] for c in CASES}
    truth = {r['point']: r['t'] for r in by_case['full_baseline']}
    groups = sorted({r['group'] for r in rows})
    gtruth = {g: [r for r in by_case['full_baseline'] if r['group'] == g] for g in groups}
    gmed = {g: float(np.median([r['t'] for r in v])) for g, v in gtruth.items()}
    ref = dict(
        midpoint=group_mean(by_case['full_baseline'], lambda r: abs(.5 - r['t'])),
        best_constant_map_median=group_mean(by_case['full_baseline'], lambda r: abs(gmed[r['group']] - r['t'])),
        nearest_tick_label=group_mean(by_case['full_baseline'], lambda r: abs(r['nearest'] / 4 - r['t'])),
        median_true_position=float(np.median(list(truth.values()))))
    pred = {c: {r['point']: r['pred'] for r in rs} for c, rs in by_case.items()}
    out = {}
    for c, rs in by_case.items():
        ticks = Counter('off' if r['tick'] is None else r['tick'] for r in rs)
        per_map, rho, dominant = [], [], []
        for g in groups:
            gr = [r for r in rs if r['group'] == g]
            counts = Counter(r['pred'] for r in gr)
            per_map.append(len(counts))
            dominant.append(counts.most_common(1)[0][1] / len(gr))
            rho.append(spearman([r['t'] for r in gr], [r['p'] for r in gr]))
        valid_rho = [x for x in rho if x is not None]
        map_answer = [float(np.median([r['p'] for r in rs if r['group'] == g])) for g in groups]
        off = [r for r in rs if r['tick'] is None]
        on = [r for r in rs if r['tick'] is not None]
        out[c] = dict(
            n=len(rs), mae=group_mean(rs, lambda r: abs(r['p'] - r['t'])),
            signed_error=group_mean(rs, lambda r: r['p'] - r['t']),
            median_answer_position=float(np.median([r['p'] for r in rs])),
            answer_share={str(k): ticks.get(k, 0) / len(rs) for k in [0, 1, 2, 3, 4, 'off']},
            distinct_answers_per_map=dict(median=float(np.median(per_map)), min=min(per_map), max=max(per_map)),
            maps_one_answer_covers_90pct=sum(d >= .9 for d in dominant),
            median_within_map_spearman=float(np.median(valid_rho)) if valid_rho else None,
            maps_with_constant_answer=sum(x is None for x in rho),
            maps_within_map_spearman_ge_05=sum(x is not None and x >= .5 for x in rho),
            between_map_spearman_median_answer_vs_median_truth=spearman([gmed[g] for g in groups], map_answer),
            map_median_answer=dict(zip(groups, map_answer)),
            off_tick=dict(n=len(off), mae_pooled=float(np.mean([abs(r['p'] - r['t']) for r in off])) if off else None,
                          on_tick_mae_pooled=float(np.mean([abs(r['p'] - r['t']) for r in on])) if on else None),
            same_answer_as=dict(full_baseline=float(np.mean([pred['full_baseline'][r['point']] == r['pred'] for r in rs])),
                                scale_1x=float(np.mean([pred['scale_1x'][r['point']] == r['pred'] for r in rs]))))
    return dict(note='Exploratory, post hoc analysis of frozen v1 outputs (job 41529545); not part of the protocol.',
                references=ref, map_median_truth=gmed, conditions=out)


def plot(res, out):
    cs = res['conditions']
    keys = ['0', '1', '2', '3', '4', 'off']
    names = ['lowest tick', 'tick 2', 'middle tick', 'tick 4', 'highest tick', 'not a tick label']
    colors = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725', '#bbbbbb']
    fig, ax = plt.subplots(figsize=(8, 4.5))
    left = np.zeros(len(CASES))
    y = np.arange(len(CASES))[::-1]
    for k, n, col in zip(keys, names, colors):
        v = np.array([cs[c]['answer_share'][k] * 100 for c in CASES])
        ax.barh(y, v, left=left, color=col, label=n, edgecolor='white', linewidth=.5)
        left += v
    ax.set(yticks=y, yticklabels=[LABELS[c] for c in CASES], xlabel='% of 380 answers', xlim=(0, 100),
           title='What the model answered (v1, value prompt)')
    ax.legend(ncol=3, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.14))
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(out / f'failure_answer_mix.{ext}', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    truth = res['map_median_truth']
    for ax, c in zip(axes, ['full_baseline', 'scale_5x']):
        g = sorted(truth)
        ax.scatter([truth[k] for k in g], [cs[c]['map_median_answer'][k] for k in g], s=40, color='#3b528b')
        ax.plot([0, 1], [0, 1], ':', color='gray')
        r = cs[c]['between_map_spearman_median_answer_vs_median_truth']
        ax.set(title=f"{LABELS[c]}: ρ across maps = {r:.2f}" if r is not None else LABELS[c],
               xlabel="map's median true position", xlim=(0, 1), ylim=(0, 1))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel("map's median answered position")
    fig.suptitle('Does the model at least get each map\'s typical value? (19 maps; dotted = correct)', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(out / f'failure_map_level.{ext}', dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1/continuous-value-41529545')
    ap.add_argument('--dataset', type=Path, default=ROOT / 'experiments/continuous-value-v1')
    ap.add_argument('--out', type=Path, default=ROOT / 'analysis/hpc-continuous-value-v1')
    a = ap.parse_args()
    res = analyse(load(a.run, a.dataset))
    (a.out / 'failure_analysis.json').write_text(json.dumps(res, indent=1) + '\n')
    plot(res, a.out)
    print(json.dumps(res['references'], indent=1))
    for c in CASES:
        s = res['conditions'][c]
        print(f"{c:13s} MAE {s['mae']:.3f} bias {s['signed_error']:+.3f} med ans {s['median_answer_position']:.2f} "
              f"ticks {[round(s['answer_share'][k] * 100) for k in ['0', '1', '2', '3', '4', 'off']]} "
              f"distinct/map {s['distinct_answers_per_map']} 90%maps {s['maps_one_answer_covers_90pct']} "
              f"rho {s['median_within_map_spearman']} const {s['maps_with_constant_answer']} ge.5 {s['maps_within_map_spearman_ge_05']} "
              f"between {s['between_map_spearman_median_answer_vs_median_truth']} off {s['off_tick']} "
              f"same {s['same_answer_as']}")


if __name__ == '__main__':
    main()
