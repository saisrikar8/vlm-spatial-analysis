#!/usr/bin/env python3
"""Array-grounded continuous-value maps, paired inference, and source-level MAE."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table

PROMPT = (
    "Read the numerical value at the EXACT CENTER of the red circular marker using "
    "the continuous colorbar at the bottom. The target is the single map pixel at "
    "the center, underneath the marker, before the marker was drawn. Do not average "
    "the circle, choose its most common color, or use the marker outline color. "
    "Estimate between colorbar ticks when needed. Return only one numerical value "
    "in the colorbar's units, with no explanation."
)
SETTINGS = {
    'low': dict(min_pixels=125440, max_pixels=125440),
    'baseline': dict(min_pixels=3136, max_pixels=1003520),
    'high': dict(min_pixels=2007040, max_pixels=2007040),
}
CASES = {
    'full_low': ('full', 'low'), 'full_baseline': ('full', 'baseline'),
    'full_high': ('full', 'high'), 'scale_1x': ('scale_1x', 'baseline'),
    'scale_3x': ('scale_3x', 'baseline'), 'scale_4x': ('scale_4x', 'baseline'),
    'scale_5x': ('scale_5x', 'baseline'), 'context_65': ('context_65', 'baseline'),
    'context_129': ('context_129', 'baseline'), 'context_257': ('context_257', 'baseline'),
}
GENERATION = dict(do_sample=False, num_beams=1, repetition_penalty=1., max_new_tokens=24, use_cache=True)
LAND_URL = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_land.geojson'
LAND_SHA256 = '9e0729ee253ca7d7a5c4ae9395fb1902264c5377c52e224d13dd85010e2835d9'


def prepare(out):
    import numpy as np
    import netCDF4
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import colormaps
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from shapely import contains_xy

    if out.exists():
        raise ValueError('Choose a new dataset path')
    source = ROOT / 'data/ilamb-gridded-v2'
    land_path = ROOT / 'data/geography/ne_110m_land.geojson'
    assert sha(land_path) == LAND_SHA256, 'Land mask changed'
    land = unary_union([shape(f['geometry']) for f in json.loads(land_path.read_text())['features']])
    # Plate carrée pixel centers. No inverse mapping of historical screenshots.
    pxlon = -180 + (np.arange(750) + .5) * 360 / 750
    pxlat = 90 - (np.arange(375) + .5) * 180 / 375
    xx, yy = np.meshgrid(pxlon, pxlat)
    land_pixels = contains_xy(land, xx, yy)
    figures = json.loads((source / 'manifest.json').read_text())['figures']
    groups = {}
    for f in figures:
        groups.setdefault(f['source_group'], f)  # one map per recorded source group
    figures = [groups[g] for g in sorted(groups)]
    out.mkdir(parents=True)
    (out / 'images').mkdir()
    (out / 'arrays').mkdir()
    font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
    try:
        font = ImageFont.truetype(font_path, 19)
    except OSError:
        font = ImageFont.truetype('DejaVuSans.ttf', 19)
    rng = np.random.default_rng(20261118)
    entries, sources = [], []
    cmap = colormaps['viridis']
    for si, f in enumerate(figures):
        nc = source / f['netcdf_path']
        assert sha(nc) == f['netcdf_sha256']
        with netCDF4.Dataset(nc) as ds:
            var = ds[f['grid']['variable']]
            a = np.ma.asarray(var[:]).filled(np.nan).astype(float)
            group = var.group()
            lat = np.asarray(group.variables[f['grid']['latitude']][:], dtype=float)
            lon = np.asarray(group.variables[f['grid']['longitude']][:], dtype=float)
            units = getattr(var, 'units', 'unspecified')
            assert var.dimensions == (f['grid']['latitude'], f['grid']['longitude'])
        assert a.shape == (len(lat), len(lon)) and lat.ndim == lon.ndim == 1
        ri = np.abs(lat[:, None] - pxlat).argmin(axis=0)
        ci = np.abs((lon[:, None] - pxlon + 180) % 360 - 180).argmin(axis=0)
        pixels = a[ri[:, None], ci[None, :]]
        valid = land_pixels & np.isfinite(pixels)
        if valid.sum() < 100:
            raise ValueError(f'Insufficient finite land: {f["id"]}')
        # Full finite-land range, avoiding clipping targets to percentile limits.
        lo, hi = float(pixels[valid].min()), float(pixels[valid].max())
        if not hi > lo:
            raise ValueError('Constant field')
        rgb = np.round(cmap(np.clip(np.nan_to_num((pixels-lo)/(hi-lo)), 0, 1))[..., :3] * 255).astype('uint8')
        rgb[~valid] = (230, 230, 230)
        clean = Image.new('RGB', (795, 625), 'white')
        clean.paste(Image.fromarray(rgb), (45, 45))
        draw = ImageDraw.Draw(clean)
        draw.text((420, 18), 'Longitude: -180 to 180 | Latitude: 90 to -90', fill='black', font=font, anchor='mm')
        gradient = np.tile(np.round(cmap(np.linspace(0, 1, 600))[:, :3] * 255).astype('uint8'), (35, 1, 1))
        clean.paste(Image.fromarray(gradient), (95, 535))
        for t in np.linspace(0, 1, 5):
            x = round(95 + 599*t)
            draw.line((x, 570, x, 576), fill='black', width=1)
            draw.text((x, 590), f'{lo+t*(hi-lo):.3g}', fill='black', font=font, anchor='mm')
        draw.text((395, 615), units, fill='black', font=font, anchor='mm')
        source_id = f'source{si:02d}'
        clean_path = f'images/{source_id}-clean.png'
        clean.save(out / clean_path)
        array_path = f'arrays/{source_id}.npz'
        np.savez_compressed(out / array_path, values=a, latitude=lat, longitude=lon,
                            row_index=ri, column_index=ci, pixel_values=pixels, valid_land=valid)
        # Exclude points within 4 display pixels of ocean/no-data, plus crop edges.
        eligible = valid.copy()
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                eligible &= np.roll(valid, (dy, dx), axis=(0, 1))
        eligible[:33] = False
        eligible[-33:] = False
        eligible[:, :33] = False
        eligible[:, -33:] = False
        candidates = np.argwhere(eligible)
        rng.shuffle(candidates)
        selected = []
        # Spatially separated uniform random land pixels; no output-based selection.
        for y, x in candidates:
            if all((int(x)-sx)**2 + (int(y)-sy)**2 >= 16**2 for sy, sx in selected):
                selected.append((int(y), int(x)))
            if len(selected) == 20:
                break
        if len(selected) != 20:
            raise ValueError('Cannot fill source point quota')
        split = 'development' if si < 2 else 'test'
        sources.append(dict(source_id=source_id, source_group=f['source_group'], source_url=f['netcdf_url'],
                            netcdf_sha256=sha(nc), variable=f['grid']['variable'], units=units,
                            vmin=lo, vmax=hi, array=array_path, array_sha256=sha(out/array_path),
                            clean_image=clean_path, clean_image_sha256=sha(out/clean_path), split=split))
        for pi, (y, x) in enumerate(selected):
            px, py = x+45, y+45
            value = float(a[ri[y], ci[x]])
            assert value == float(pixels[y, x])
            assert clean.getpixel((px, py)) == tuple(rgb[y, x])
            full = clean.copy()
            d = ImageDraw.Draw(full)
            d.ellipse((px-8, py-8, px+8, py+8), outline='white', width=4)
            d.ellipse((px-7, py-7, px+7, py+7), outline='red', width=3)
            assert full.getpixel((px, py)) == clean.getpixel((px, py))
            region = full.crop((px-32, py-32, px+33, py+33))
            variants = {'full': full}
            for scale in (1, 3, 4, 5):
                im = full.copy()
                im.paste((191, 191, 191), (0, 0, 795, 520))
                width = 65*scale
                im.paste(region.resize((width, width), Image.Resampling.NEAREST), (397-width//2, 252-width//2))
                # Even-width scale 4 places the center pixel in a 4×4 block containing this location.
                assert im.getpixel((397, 252)) == clean.getpixel((px, py))
                variants[f'scale_{scale}x'] = im
            for size in (65, 129, 257):
                im = full.copy()
                im.paste((191, 191, 191), (0, 0, 795, 520))
                half = size//2
                box = (max(45, px-half), max(45, py-half), min(795, px+half+1), min(420, py+half+1))
                im.paste(full.crop(box), box[:2])
                variants[f'context_{size}'] = im
            pid = f'{source_id}-point{pi:02d}'
            paths = {}
            for variant, im in variants.items():
                assert im.crop((0, 520, 795, 625)).tobytes() == full.crop((0, 520, 795, 625)).tobytes()
                path = f'images/{pid}-{variant}.png'
                im.save(out/path)
                paths[variant] = path
            order = list(CASES)
            offset = (si*20+pi) % len(order)
            for case in order[offset:] + order[:offset]:
                variant, resolution = CASES[case]
                path = paths[variant]
                entries.append(dict(id=f'{pid}-{case}', point_id=pid, source_group=f['source_group'],
                    source_id=source_id, split=split, pilot=(split=='development' and pi<2),
                    case=case, resolution=resolution, image=path, image_sha256=sha(out/path),
                    reference=value, vmin=lo, vmax=hi, units=units, x=px, y=py,
                    array_row=int(ri[y]), array_column=int(ci[x]),
                    latitude=float(lat[ri[y]]), longitude=float(lon[ci[x]]),
                    reference_rgb=rgb[y, x].tolist()))
    manifest = dict(experiment='continuous_value_v1', prompt=PROMPT, model=MODEL, revision=REVISION,
        settings=SETTINGS, generation=GENERATION, seed=20261118, projection='plate_carree',
        rendering='nearest source-cell center per display pixel; no bilinear interpolation',
        land_mask=dict(url=LAND_URL, sha256=sha(land_path), resolution='110m; 4-pixel interior margin'),
        source_manifest_sha256=sha(source/'manifest.json'), sources=sources, entries=entries)
    dump(out/'manifest.json', manifest)
    table(out/'answer_key.csv', entries)
    print(f'Prepared {len(sources)} source groups, {len(entries)//len(CASES)} points, {len(entries)} calls')


def number(text):
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', text.strip()):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def evaluate(dataset, out):
    manifest = json.loads((dataset/'manifest.json').read_text())
    meta = json.loads((out/'run.json').read_text())
    assert meta['manifest_sha256'] == sha(dataset/'manifest.json')
    entries = [e for e in manifest['entries'] if (e['pilot'] if meta['selection']=='pilot' else e['split']=='test')]
    raw = [json.loads(line) for line in (out/'responses.jsonl').read_text().splitlines()]
    byid = {r['id']: r for r in raw}
    assert len(byid) == len(raw) and set(byid) <= {e['id'] for e in entries}
    rows = []
    for e in entries:
        r = byid.get(e['id'], {})
        p = number(r.get('raw_response', '')) if r.get('status')=='ok' else None
        error = abs(p-e['reference']) if p is not None else None
        rows.append(dict(id=e['id'], point_id=e['point_id'], source_group=e['source_group'],
            source_id=e['source_id'], case=e['case'], units=e['units'], reference=e['reference'],
            prediction=p, valid=p is not None, absolute_error=error,
            normalized_absolute_error=error/(e['vmax']-e['vmin']) if error is not None else None,
            raw_response=r.get('raw_response', ''), status=r.get('status', 'missing')))
    table(out/'answers.csv', rows)
    summary = {}
    for case in CASES:
        rs = [r for r in rows if r['case']==case]
        per_source = {}
        for group in sorted({r['source_group'] for r in rs}):
            gs = [r for r in rs if r['source_group']==group]
            vs = [r for r in gs if r['valid']]
            per_source[group] = dict(n=len(gs), valid=len(vs), units=gs[0]['units'],
                mae_valid=statistics.mean(r['absolute_error'] for r in vs) if vs else None,
                normalized_mae_valid=statistics.mean(r['normalized_absolute_error'] for r in vs) if vs else None)
        values = [g['normalized_mae_valid'] for g in per_source.values() if g['valid']]
        summary[case] = dict(n=len(rs), valid=sum(r['valid'] for r in rs),
            sources_with_valid=len(values), sources_total=len(per_source),
            source_equal_normalized_mae_valid=statistics.mean(values) if values else None, per_source=per_source)
    dump(out/'summary.json', summary)
    # Each contrast uses the same valid points in both conditions, grouped by source.
    # Negative differences mean lower error in the first condition.
    import numpy as np
    contrasts = {}
    lookup = {(r['point_id'], r['case']): r for r in rows}
    for first, second in [('scale_3x','scale_1x'), ('scale_4x','scale_1x'),
                          ('scale_5x','scale_1x'), ('context_65','full_baseline'),
                          ('context_129','full_baseline'), ('context_257','full_baseline'),
                          ('full_low','full_baseline'), ('full_high','full_baseline')]:
        grouped = {}
        for row in rows:
            if row['case'] != first:
                continue
            other = lookup[(row['point_id'], second)]
            if row['valid'] and other['valid']:
                grouped.setdefault(row['source_group'], []).append(
                    row['normalized_absolute_error']-other['normalized_absolute_error'])
        means = np.array([statistics.mean(v) for v in grouped.values()])
        interval = None
        if len(means) >= 2:
            rng = np.random.default_rng(20261118)
            sampled = rng.choice(means, size=(10000, len(means)), replace=True).mean(axis=1)
            interval = np.quantile(sampled, [.025, .975]).tolist()
        contrasts[f'{first}_minus_{second}'] = dict(
            paired_valid_points=sum(map(len, grouped.values())), source_groups=len(means),
            source_equal_mean_normalized_error_difference=float(means.mean()) if len(means) else None,
            source_bootstrap_95_percent_interval=interval,
            note='Source-group bootstrap is descriptive; source groups may share products or model outputs.')
    dump(out/'paired_contrasts.json', contrasts)
    print(json.dumps(summary, indent=2))


def run(dataset, out, selection):
    import os
    import time
    import torch
    import importlib.metadata
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    from resolution_color_matching import input_record
    if out.exists():
        raise ValueError('Choose new output')
    m = json.loads((dataset/'manifest.json').read_text())
    assert m['prompt']==PROMPT and m['settings']==SETTINGS and m['generation']==GENERATION
    assert m['model']==MODEL and m['revision']==REVISION
    entries = [e for e in m['entries'] if (e['pilot'] if selection=='pilot' else e['split']=='test')]
    assert entries
    for e in entries:
        assert sha(dataset/e['image'])==e['image_sha256']
    out.mkdir(parents=True)
    meta = dict(status='loading', selection=selection, expected_calls=len(entries),
        manifest_sha256=sha(dataset/'manifest.json'), script_sha256=sha(__file__),
        model=MODEL, revision=REVISION, prompt=PROMPT, settings=SETTINGS, generation=GENERATION,
        job_id=os.getenv('SLURM_JOB_ID'), packages={p:importlib.metadata.version(p) for p in ['torch','transformers','pillow','accelerate']})
    dump(out/'run.json', meta)
    set_seed(20261118)
    processors = {key:AutoProcessor.from_pretrained(MODEL, revision=REVISION, **s) for key,s in SETTINGS.items()}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, revision=REVISION,
        torch_dtype=torch.bfloat16, device_map={'':'cuda'}, attn_implementation='sdpa').eval()
    with (out/'responses.jsonl').open('x') as stream:
        for e in entries:
            with Image.open(dataset/e['image']) as im:
                image = im.convert('RGB')
            processor = processors[e['resolution']]
            inputs, info = input_record(processor, image, PROMPT)
            record = dict(id=e['id'], **info)
            generated = None
            try:
                inputs = inputs.to(model.device)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, **GENERATION)
                torch.cuda.synchronize()
                record.update(status='ok', raw_response=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:], skip_special_tokens=True)[0], generation_seconds=time.perf_counter()-started)
            except torch.cuda.OutOfMemoryError as error:
                record.update(status='oom', raw_response='', error=str(error))
            finally:
                del inputs, generated
                torch.cuda.empty_cache()
            stream.write(json.dumps(record)+'\n')
            stream.flush()
            print(e['id'], record['status'], flush=True)
    meta['status']='finished'
    dump(out/'run.json', meta)
    evaluate(dataset, out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    p.add_argument('--dataset', type=Path, default=ROOT/'experiments/continuous-value-v1')
    p.add_argument('--output', type=Path)
    p.add_argument('--selection', choices=['pilot', 'test'], default='pilot')
    args = p.parse_args()
    if args.mode=='prepare':
        prepare(args.dataset)
    elif args.output is None:
        p.error('--output required')
    elif args.mode=='evaluate':
        evaluate(args.dataset, args.output)
    else:
        run(args.dataset, args.output, args.selection)
