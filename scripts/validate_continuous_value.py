#!/usr/bin/env python3
"""Audit a downloaded continuous-value run and recompute its MAE independently.

Expected workflow for a run downloaded from HPC:
  1. copy the HPC summary.json, paired_contrasts.json and answers.csv into <run>/hpc-original/
  2. python scripts/continuous_value.py evaluate --output <run>     (local rescore, frozen code)
  3. python scripts/validate_continuous_value.py --run <run> --job-id <id> --write <json>

This script never modifies the run directory. It recomputes source-equal normalized MAE
from responses.jsonl and the manifest with its own parser, and compares that, the local
rescore and the preserved HPC summaries.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_SCRIPT_SHA = 'ba46aa00a8970a64819498765d60dc9b95d7e02a6ceaa0b0853da516899282eb'
FROZEN_MANIFEST_SHA = 'c3c841975def3f1abc4f6fa2742010b4bfc2128498346e585e57d15f5af25d2d'
FULL_TOKENS = {'full_low': 154, 'full_baseline': 616, 'full_high': 2610}
TOL = 1e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(text):
    """Independent strict parser: the whole response must be one finite decimal or scientific number."""
    text = text.strip()
    if not text or any(c not in '0123456789+-.eE' for c in text):
        return None
    lowered = text.lower()
    if lowered.count('e') > 1:
        return None
    mantissa, _, exponent = lowered.partition('e')
    if mantissa[:1] in '+-':
        mantissa = mantissa[1:]
    if exponent[:1] in '+-':
        exponent = exponent[1:]
    if mantissa in {'', '.'} or mantissa.count('.') > 1 or not mantissa.replace('.', '').isdigit():
        return None
    if 'e' in lowered and not exponent.isdigit():
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=TOL, abs_tol=TOL)


def compare_summaries(a, b):
    diffs = []
    for case in sorted(set(a) | set(b)):
        if case not in a or case not in b:
            diffs.append(f'{case}: missing in one summary')
            continue
        for key in ('n', 'valid', 'sources_with_valid', 'sources_total'):
            if a[case][key] != b[case][key]:
                diffs.append(f'{case}.{key}: {a[case][key]} vs {b[case][key]}')
        if not close(a[case]['source_equal_normalized_mae_valid'], b[case]['source_equal_normalized_mae_valid']):
            diffs.append(f'{case}.source_equal_normalized_mae_valid differs')
    return diffs


def compare_contrasts(a, b):
    diffs = []
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            diffs.append(f'{name}: missing in one file')
            continue
        x, y = a[name], b[name]
        for key in ('paired_valid_points', 'source_groups'):
            if x[key] != y[key]:
                diffs.append(f'{name}.{key}: {x[key]} vs {y[key]}')
        if not close(x['source_equal_mean_normalized_error_difference'], y['source_equal_mean_normalized_error_difference']):
            diffs.append(f'{name}.difference differs')
        ia, ib = x['source_bootstrap_95_percent_interval'], y['source_bootstrap_95_percent_interval']
        if (ia is None) != (ib is None) or (ia and not all(close(p, q) for p, q in zip(ia, ib))):
            diffs.append(f'{name}.interval differs')
    return diffs


def compare_answers(a_path, b_path):
    def load(p):
        with open(p) as f:
            return {r['id']: r for r in csv.DictReader(f)}
    a, b = load(a_path), load(b_path)
    if set(a) != set(b):
        return [f'answers.csv id sets differ ({len(a)} vs {len(b)})']
    diffs = []
    for i in a:
        for k in ('prediction', 'valid', 'absolute_error', 'normalized_absolute_error', 'status', 'raw_response'):
            u, v = a[i][k], b[i][k]
            if u == v:
                continue
            try:
                if close(float(u), float(v)):
                    continue
            except ValueError:
                pass
            diffs.append(f'{i}.{k}: {u!r} vs {v!r}')
    return diffs[:50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, default=ROOT / 'experiments/continuous-value-v1')
    ap.add_argument('--job-id', required=True)
    ap.add_argument('--write', type=Path)
    args = ap.parse_args()

    failures, notes = [], []

    def check(ok, msg):
        if not ok:
            failures.append(msg)

    manifest_path = args.dataset / 'manifest.json'
    check(sha(manifest_path) == FROZEN_MANIFEST_SHA, 'local manifest hash != frozen')
    check(sha(ROOT / 'scripts/continuous_value.py') == FROZEN_SCRIPT_SHA,
          'local scorer hash != frozen (local rescore would not use frozen code)')
    manifest = json.loads(manifest_path.read_text())
    meta = json.loads((args.run / 'run.json').read_text())
    check(meta.get('status') == 'finished', f"run.json status = {meta.get('status')}")
    check(str(meta.get('job_id')) == args.job_id, f"run.json job_id = {meta.get('job_id')}")
    check(meta.get('manifest_sha256') == FROZEN_MANIFEST_SHA, 'run.json manifest hash != frozen')
    check(meta.get('script_sha256') == FROZEN_SCRIPT_SHA, 'run.json script hash != frozen')
    selection = meta['selection']

    entries = {e['id']: e for e in manifest['entries']}
    selected = {i for i, e in entries.items() if (e['pilot'] if selection == 'pilot' else e['split'] == 'test')}
    raw = [json.loads(line) for line in (args.run / 'responses.jsonl').read_text().splitlines() if line.strip()]
    ids = [r['id'] for r in raw]
    dup = [i for i, c in Counter(ids).items() if c > 1]
    check(not dup, f'{len(dup)} duplicate response ids')
    check(len(set(ids)) == meta['expected_calls'] == len(selected),
          f"unique ids {len(set(ids))}, expected_calls {meta['expected_calls']}, selection size {len(selected)}")
    extra = set(ids) - selected
    check(not extra, f'{len(extra)} response ids outside the {selection} selection')
    missing = selected - set(ids)
    check(not missing, f'{len(missing)} selected ids have no response')
    if selection == 'test':
        dev_groups = {e['source_group'] for e in entries.values() if e['split'] == 'development'}
        leaked = {entries[i]['source_group'] for i in ids if i in entries} & dev_groups
        check(not leaked, f'development source groups present: {sorted(leaked)}')

    statuses = Counter(r.get('status') for r in raw)
    tokens = defaultdict(Counter)
    for r in raw:
        if r['id'] in entries:
            tokens[entries[r['id']]['case']][r.get('visual_tokens')] += 1
    for case, expected in FULL_TOKENS.items():
        check(set(tokens[case]) <= {expected}, f'{case} visual tokens {dict(tokens[case])}, expected {expected}')
    for case, counts in tokens.items():
        if len(counts) > 1:
            notes.append(f'{case} has multiple visual-token counts: {dict(counts)}')

    # Independent scoring from raw responses and the manifest.
    byid = {r['id']: r for r in raw}
    per = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    invalid_examples = []
    out_of_range = Counter()
    for i in sorted(selected):
        e, r = entries[i], byid.get(i, {})
        p = parse(r.get('raw_response', '')) if r.get('status') == 'ok' else None
        counts[e['case']]['n'] += 1
        if p is None:
            if len(invalid_examples) < 20:
                invalid_examples.append(dict(id=i, status=r.get('status', 'missing'), raw=r.get('raw_response')))
            continue
        counts[e['case']]['valid'] += 1
        if not e['vmin'] <= p <= e['vmax']:
            out_of_range[e['case']] += 1
        per[e['case']][e['source_group']].append(abs(p - e['reference']) / (e['vmax'] - e['vmin']))
    independent = {}
    for case in sorted(counts):
        means = [statistics.mean(v) for v in per[case].values()]
        independent[case] = dict(n=counts[case]['n'], valid=counts[case]['valid'],
                                 sources_with_valid=len(means),
                                 source_equal_normalized_mae_valid=statistics.mean(means) if means else None,
                                 out_of_colorbar_range=out_of_range[case])
    n_per_case = {c['n'] for c in independent.values()}
    check(len(n_per_case) == 1, f'unequal denominators across cases: {n_per_case}')

    local = json.loads((args.run / 'summary.json').read_text())
    for case, ind in independent.items():
        loc = local.get(case)
        ok = (loc is not None and loc['n'] == ind['n'] and loc['valid'] == ind['valid']
              and loc['sources_with_valid'] == ind['sources_with_valid']
              and close(loc['source_equal_normalized_mae_valid'], ind['source_equal_normalized_mae_valid']))
        check(ok, f'{case}: independent recomputation disagrees with local summary.json')

    hpc_dir = args.run / 'hpc-original'
    hpc_comparison = None
    if hpc_dir.is_dir():
        hpc_comparison = dict(
            summary=compare_summaries(json.loads((hpc_dir / 'summary.json').read_text()), local),
            paired_contrasts=compare_contrasts(json.loads((hpc_dir / 'paired_contrasts.json').read_text()),
                                               json.loads((args.run / 'paired_contrasts.json').read_text())),
            answers=compare_answers(hpc_dir / 'answers.csv', args.run / 'answers.csv'))
        for k, v in hpc_comparison.items():
            check(not v, f'HPC {k} differs from local rescore ({len(v)} differences)')
    else:
        notes.append('No hpc-original/ directory: HPC summaries were not compared with the local rescore.')

    report = dict(job_id=args.job_id, selection=selection, passed=not failures, failures=failures, notes=notes,
                  responses=len(raw), unique_ids=len(set(ids)), expected_calls=meta['expected_calls'],
                  statuses=dict(statuses), visual_tokens={c: dict(v) for c, v in sorted(tokens.items())},
                  source_groups=len({entries[i]['source_group'] for i in selected}),
                  independent_summary=independent, invalid_examples=invalid_examples,
                  hpc_vs_local=hpc_comparison)
    text = json.dumps(report, indent=2, default=str)
    if args.write:
        args.write.write_text(text + '\n')
    print(text)
    raise SystemExit(0 if not failures else 1)


if __name__ == '__main__':
    main()
