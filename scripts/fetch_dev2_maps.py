"""Download development-set-2 maps: ILAMB global mean-state NetCDFs from source groups not used in v1.

Rule (fixed before downloading): every catalog group not among the 21 continuous-value-v1 groups;
models shuffled per group with a fixed seed; keep the first 4 that are 2-D lat/lon grids. A group is
abandoned after 2 consecutive non-gridded files (site-based benchmarks give 1-D site series).
"""
import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_ilamb_data import Client, download_netcdf, inspect_grid, write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--catalog', type=Path, default=ROOT / 'data/ilamb_maps/catalog.json')
    ap.add_argument('--v1-manifest', type=Path, default=ROOT / 'experiments/continuous-value-v1/manifest.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'data/ilamb-dev2')
    ap.add_argument('--per-group', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20261119)
    ap.add_argument('--delay', type=float, default=0.5)
    a = ap.parse_args()

    catalog = json.loads(a.catalog.read_text())
    v1_groups = {s['source_group'] for s in json.loads(a.v1_manifest.read_text())['sources']}
    groups = {}
    for f in catalog['figures']:
        if f['region'] == 'global' and f['plot'] == 'timeint' and f['source_group'] not in v1_groups:
            groups.setdefault(f['source_group'], []).append(f)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),
        v1_manifest_sha256=hashlib.sha256(a.v1_manifest.read_bytes()).hexdigest(),
        rule=__doc__.strip(), per_group=a.per_group, seed=a.seed,
        excluded_v1_groups=sorted(v1_groups), figures=[], exclusions=[], errors=[], done_groups=[])
    client, pages = Client(a.delay), {}
    for gi, group in enumerate(sorted(groups)):
        if group in manifest['done_groups']:
            continue
        items = sorted(groups[group], key=lambda x: x['model'])
        random.Random(f'{a.seed}:{group}').shuffle(items)
        kept, misses = 0, 0
        for item in items:
            if kept >= a.per_group or misses >= 2:
                break
            record = dict(item)
            try:
                download_netcdf(client, record, out, pages)
                grid = inspect_grid(out / record['netcdf_path'], 'timeint')
            except (OSError, ValueError) as error:
                manifest['errors'].append(dict(url=item['image_url'], error=str(error)))
                continue
            if not grid['eligible']:
                misses += 1
                manifest['exclusions'].append(dict(url=item['image_url'], netcdf_path=record['netcdf_path'], **grid))
                (out / record['netcdf_path']).unlink()  # keep only usable grids on disk
                continue
            misses = 0
            record['grid'] = grid
            manifest['figures'].append(record)
            kept += 1
        manifest['done_groups'].append(group)
        write_json(path, manifest)
        print(f'{gi + 1}/{len(groups)} {group.rsplit("/", 2)[-2]}: kept {kept}', file=sys.stderr, flush=True)
    n_groups = len({f["source_group"] for f in manifest["figures"]})
    print(f'{len(manifest["figures"])} maps from {n_groups} groups; '
          f'{len(manifest["exclusions"])} non-gridded, {len(manifest["errors"])} errors')


if __name__ == '__main__':
    main()
