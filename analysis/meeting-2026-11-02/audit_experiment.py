"""Read-only checks of frozen inputs, native exports, and archived raw responses."""
import ast
import collections
import csv
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_vlm import parse_reading, parse_direct


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def npy(path):
    with path.open('rb') as f:
        assert f.read(6) == b'\x93NUMPY'
        major, minor = f.read(2)
        size = struct.unpack('<H' if major == 1 else '<I', f.read(2 if major == 1 else 4))[0]
        header = ast.literal_eval(f.read(size).decode('latin1'))
        offset = f.tell()
        assert not header['fortran_order']
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), header, offset


def main():
    data = ROOT / 'data/ilamb-gridded-v2'
    frozen = ROOT / 'experiments/random-pairs'
    manifest = json.loads((frozen / 'manifest.json').read_text())
    aligned = json.loads((data / 'alignment.json').read_text())['records']
    image, ih, io = npy(data / 'images.npy')
    native, nh, no = npy(data / 'numerical.npy')
    assert ih['descr'] == '|u1' and nh['descr'] == '<f8'
    truths = {r['example_id']: r for r in csv.DictReader((frozen / 'ground_truth.csv').open())}
    checks = collections.Counter()
    point_rows = []
    for name, digest in manifest['source_sha256'].items():
        assert sha(data / name) == digest
        checks['source_hashes_verified'] += 1
    for e in manifest['examples']:
        for key in ['image', 'clean_image', 'reference']:
            assert sha(frozen / e[key]) == e[key + '_sha256']
            checks['frozen_hashes_verified'] += 1
        ref = json.loads((frozen / e['reference']).read_text())
        for p in ref['points']:
            offset = no + 8 * (e['sample'] * nh['shape'][1] + p['flat_index'])
            value = struct.unpack_from('<d', native, offset)[0]
            assert value == p['value'] == float(truths[e['id']]['true_' + p['label'].lower()])
            checks['native_point_values_verified'] += 1
            x, y = map(round, p['pixel'])
            h, w = ih['shape'][1:3]
            assert 0 <= x < w and 0 <= y < h
            pos = io + ((e['sample'] * h + y) * w + x) * 3
            rgb = tuple(image[pos:pos+3])
            gray = max(rgb) - min(rgb) <= 3
            checks['near_gray_centers'] += gray
            point_rows.append(dict(example_id=e['id'], label=p['label'], value=value,
                x=x, y=y, rgb=str(rgb), near_gray_center=gray))
    all_runs = {}
    for name in ['random-40147869', 'random-40182581']:
        run = ROOT / 'runs3' / name
        counts = collections.Counter()
        causes = collections.defaultdict(collections.Counter)
        signatures = set()
        for path in sorted(run.glob('*/predictions.csv')):
            meta = json.loads(path.with_name('run.json').read_text())
            signatures.add(json.dumps(dict(model=meta['model'], revision=meta['resolved_revision'],
                prompts=meta['prompts'], script=meta['script_sha256'], packages=meta['packages'],
                settings={k:v for k,v in meta['options'].items() if k not in ['map-index','output']}), sort_keys=True))
            counts['maps'] += 1
            raw_cache = {}
            for r in csv.DictReader(path.open()):
                eid = r['example_id']; trial = int(r['trial'])
                keys = ['verbose'] if r['experiment'] == 'verbose' else ['difference','ratio','ordering']
                parsed = {}
                for key in keys:
                    cachekey = (eid, key)
                    if cachekey not in raw_cache:
                        records = [json.loads(line) for line in (path.parent/'raw'/eid/(key+'.jsonl')).read_text().splitlines()]
                        assert [z['sample'] for z in records] == list(range(meta['options']['repeats']))
                        raw_cache[cachekey] = records
                    raw = raw_cache[cachekey][trial]
                    value, error = parse_reading(raw['raw_response'], ['A','B']) if key == 'verbose' else parse_direct(raw['raw_response'], key, allow_scalar=False)
                    valid = value is not None and not error and raw['complete'] and not raw['hit_token_limit']
                    parsed[key] = value if valid else None
                    if not valid:
                        cause = 'truncated' if raw['hit_token_limit'] else ('format' if error else 'null')
                        causes[key][cause] += 1
                        if cause == 'format':
                            try:
                                bare = json.loads(raw['raw_response'])
                                if type(bare) in (int,float) and math.isfinite(bare): causes[key]['bare_number_among_format'] += 1
                            except (ValueError, TypeError):
                                pass
                    counts[key + '_attempts'] += 1
                if r['experiment'] == 'verbose':
                    pair = parsed['verbose']
                    a, b = (pair['A'],pair['B']) if pair else (None,None)
                    expected = [a-b if a is not None and b is not None else None,
                        a/b if a is not None and b is not None and abs(b)>=manifest['ratio_min_abs'] else None,
                        a>b if a is not None and b is not None else None]
                else:
                    expected = [parsed[q]['answer'] if parsed[q] else None for q in keys]
                for suffix, value in zip(['difference_a_minus_b','ratio_a_over_b','a_greater_b'], expected):
                    actual = r['predicted_'+suffix]
                    assert (actual == '' if value is None else actual.lower() == str(value).lower() if isinstance(value,bool) else float(actual) == value)
                counts['prediction_rows_reproduced'] += 1
        all_runs[name] = dict(counts=counts, invalid_causes=causes, within_run_protocol_signatures=len(signatures))
    output = Path(__file__).resolve().parent
    with (output/'point_visibility_flags.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(point_rows[0])); writer.writeheader(); writer.writerows(point_rows)
    result = dict(input_checks=checks, runs=all_runs,
        note='Near-gray center is a review flag, not proof of missing data; native export equality is not geographic registration validation.')
    (output/'audit_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
