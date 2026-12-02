"""Descriptive ordering diagnostic on archived complete A/B readings; no inference."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'experiments/random-pairs'
RUN = ROOT / 'runs3/random-40182581'


def finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def main():
    manifest = json.loads((DATA / 'manifest.json').read_text())
    entries = {e['id']: e for e in manifest['examples']}
    truths = list(csv.DictReader((DATA / 'ground_truth.csv').open()))
    assert len({t['example_id'] for t in truths}) == len(truths)
    assert {t['example_id'] for t in truths} == set(entries)
    for t in truths:
        e = entries[t['example_id']]
        refpath = DATA / e['reference']
        assert hashlib.sha256(refpath.read_bytes()).hexdigest() == e['reference_sha256']
        ref = json.loads(refpath.read_text())
        assert t['map_id'] == e['map_id']
        for key, value in ref['ground_truth'].items():
            if isinstance(value, bool):
                assert t[key].lower() == str(value).lower()
            elif value is not None:
                assert float(t[key]) == value
    results = []
    hashes = {}
    for path in sorted(RUN.glob('*/predictions.csv')):
        meta = json.loads(path.with_name('run.json').read_text())
        assert meta['manifest_sha256'] == hashlib.sha256((DATA / 'manifest.json').read_bytes()).hexdigest()
        assert meta['status'] == 'finished' and meta['options']['repeats'] == 10
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        groups = collections.defaultdict(list)
        for r in csv.DictReader(path.open()):
            if r['experiment'] == 'verbose':
                groups[r['example_id']].append(r)
        for eid, rows in groups.items():
            assert len(rows) == 10 and {int(r['trial']) for r in rows} == set(range(10))
            assert entries[eid]['map_id'] == meta['map_id']
            pairs = [(finite(r['predicted_a']), finite(r['predicted_b'])) for r in rows]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            # Both conditions use precisely the same retained complete readings.
            intact = statistics.mean(a > b for a, b in pairs)
            independent = statistics.mean(a > b for a, _ in pairs for _, b in pairs)
            truth = json.loads((DATA / entries[eid]['reference']).read_text())['ground_truth']['true_a_greater_b']
            results.append(dict(example_id=eid, map_id=entries[eid]['map_id'],
                source_group=entries[eid]['source_group'], valid_readings=len(pairs),
                unique_complete_readings=len(set(pairs)), truth=truth,
                intact_probability=intact, independent_probability=independent,
                intact_brier=(intact-truth)**2, independent_brier=(independent-truth)**2,
                brier_delta_intact_minus_independent=(intact-truth)**2-(independent-truth)**2))
    with (OUT / 'dependence_ordering.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = dict(pairs=len(results), maps=len({r['map_id'] for r in results}),
        source_groups=len({r['source_group'] for r in results}),
        complete_readings=sum(r['valid_readings'] for r in results),
        attempted_readings=10*len(results),
        intact_brier=statistics.mean(r['intact_brier'] for r in results),
        independent_brier=statistics.mean(r['independent_brier'] for r in results),
        mean_delta=statistics.mean(r['brier_delta_intact_minus_independent'] for r in results),
        pairs_with_changed_probability=sum(abs(r['intact_probability']-r['independent_probability'])>1e-12 for r in results),
        input_sha256=hashes,
        limitations=['Conditional on complete finite A/B readings; excludes failed extractions in BOTH conditions.',
                    'Exact Cartesian product preserves empirical marginals of retained complete pairs.',
                    'Empirical model samples are not reference posterior samples.',
                    'Descriptive development analysis; no calibration or significance claim.',
                    'Approximate image registration remains unvalidated.',
                    'Only locally available 10-map subset; not the entire 30-map experiment.'])
    (OUT / 'dependence_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'input_sha256'}, indent=2))


if __name__ == '__main__':
    main()
