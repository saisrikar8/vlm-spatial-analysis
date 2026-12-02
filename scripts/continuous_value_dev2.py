#!/usr/bin/env python3
"""Development set 2: many maps, stratified points, value vs position prompts.

Protocol: docs/continuous-value-dev2-protocol.md. Maps come from ILAMB source groups never used in
continuous-value-v1 (data/ilamb-dev2), so prompt selection here does not touch the v1 held-out set.
Rendering is identical to v1 (viridis, plate carree, full finite-land range, 5 ticks, red marker).
"""
import argparse
import json
import statistics
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import PROMPT as V1_PROMPT, SETTINGS, LAND_SHA256
from continuous_value_diagnostic import (MAP_TARGET, PATCH_TARGET, PATCH_BOX, BASE_GENERATION,
                                         position_prompt, score, spearman)

SOURCE = ROOT / 'data/ilamb-dev2'
DATASET = ROOT / 'experiments/continuous-value-dev2'
PROMPTS = {'value': V1_PROMPT, 'map_position': position_prompt(MAP_TARGET),
           'patch_position': position_prompt(PATCH_TARGET)}
CONDITIONS = ['full-value', 'full-position', 'scale5-value', 'scale5-position', 'patch-position']
BINS = 5            # colorbar fifths
PER_BIN = 2         # points per fifth per map -> up to 10 points per map
PATCHES = [.1, .3, .5, .7, .9]
MAX_NEW_TOKENS = 24
SEED = 20261120
BOOT = 2000


def render(f, land_pixels, pxlat, pxlon, font):
    """Clean map canvas exactly as continuous_value.prepare draws it."""
    import numpy as np
    import netCDF4
    from PIL import Image, ImageDraw
    from matplotlib import colormaps
    cmap = colormaps['viridis']
    nc = SOURCE / f['netcdf_path']
    assert sha(nc) == f['netcdf_sha256']
    with netCDF4.Dataset(nc) as ds:
        var = ds[f['grid']['variable']]
        a = np.ma.asarray(var[:]).filled(np.nan).astype(float)
        group = var.group()
        lat = np.asarray(group.variables[f['grid']['latitude']][:], dtype=float)
        lon = np.asarray(group.variables[f['grid']['longitude']][:], dtype=float)
        units = getattr(var, 'units', 'unspecified')
        if var.dimensions != (f['grid']['latitude'], f['grid']['longitude']) or lat.ndim != 1:
            raise ValueError('not a (lat, lon) rectilinear grid')
    ri = np.abs(lat[:, None] - pxlat).argmin(axis=0)
    ci = np.abs((lon[:, None] - pxlon + 180) % 360 - 180).argmin(axis=0)
    pixels = a[ri[:, None], ci[None, :]]
    valid = land_pixels & np.isfinite(pixels)
    if valid.sum() < 100:
        raise ValueError('insufficient finite land')
    lo, hi = float(pixels[valid].min()), float(pixels[valid].max())
    if not hi > lo:
        raise ValueError('constant field')
    rgb = np.round(cmap(np.clip(np.nan_to_num((pixels - lo) / (hi - lo)), 0, 1))[..., :3] * 255).astype('uint8')
    rgb[~valid] = (230, 230, 230)
    clean = Image.new('RGB', (795, 625), 'white')
    clean.paste(Image.fromarray(rgb), (45, 45))
    draw = ImageDraw.Draw(clean)
    draw.text((420, 18), 'Longitude: -180 to 180 | Latitude: 90 to -90', fill='black', font=font, anchor='mm')
    gradient = np.tile(np.round(cmap(np.linspace(0, 1, 600))[:, :3] * 255).astype('uint8'), (35, 1, 1))
    clean.paste(Image.fromarray(gradient), (95, 535))
    for t in np.linspace(0, 1, 5):
        x = round(95 + 599 * t)
        draw.line((x, 570, x, 576), fill='black', width=1)
        draw.text((x, 590), f'{lo + t * (hi - lo):.3g}', fill='black', font=font, anchor='mm')
    draw.text((395, 615), units, fill='black', font=font, anchor='mm')
    return dict(a=a, ri=ri, ci=ci, pixels=pixels, valid=valid, lo=lo, hi=hi, rgb=rgb, clean=clean, units=units)


def prepare(out):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from shapely import contains_xy
    if out.exists():
        raise ValueError(f'{out} exists; use a new versioned path')
    land_path = ROOT / 'data/geography/ne_110m_land.geojson'
    assert sha(land_path) == LAND_SHA256
    land = unary_union([shape(g['geometry']) for g in json.loads(land_path.read_text())['features']])
    pxlon = -180 + (np.arange(750) + .5) * 360 / 750
    pxlat = 90 - (np.arange(375) + .5) * 180 / 375
    xx, yy = np.meshgrid(pxlon, pxlat)
    land_pixels = contains_xy(land, xx, yy)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 19)
    except OSError:
        font = ImageFont.truetype('DejaVuSans.ttf', 19)
    figures = sorted(json.loads((SOURCE / 'manifest.json').read_text())['figures'],
                     key=lambda f: (f['source_group'], f['model']))
    (out / 'images').mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    entries, maps, skipped = [], [], []

    def add(point, map_id, f, r, kind, prompts, im, reference, position):
        path = out / 'images' / f'{point}-{kind}.png'
        im.save(path)
        for prompt in prompts:
            entries.append(dict(
                id=f'{point}-{kind}-{prompt}', point_id=point, map_id=map_id, source_group=f['source_group'],
                model=f['model'], condition=f'{kind}-{prompt}', input=kind, prompt_kind=prompt,
                prompt_key='value' if prompt == 'value' else f"{'patch' if kind == 'patch' else 'map'}_position",
                image=str(path.relative_to(ROOT)), image_sha256=sha(path), reference=reference,
                reference_position=position, vmin=r['lo'], vmax=r['hi'], units=r['units']))

    for mi, f in enumerate(figures):
        map_id = f'map{mi:03d}'
        try:
            r = render(f, land_pixels, pxlat, pxlon, font)
        except ValueError as error:
            skipped.append(dict(map_id=map_id, netcdf_url=f['netcdf_url'], reason=str(error)))
            continue
        valid, pixels, clean = r['valid'], r['pixels'], r['clean']
        eligible = valid.copy()
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                eligible &= np.roll(valid, (dy, dx), axis=(0, 1))
        eligible[:33] = eligible[-33:] = False
        eligible[:, :33] = eligible[:, -33:] = False
        pos = (pixels - r['lo']) / (r['hi'] - r['lo'])
        selected, per_bin = [], []
        for b in range(BINS):
            in_bin = eligible & (pos >= b / BINS) & ((pos < (b + 1) / BINS) if b < BINS - 1 else (pos <= 1))
            candidates = np.argwhere(in_bin)
            rng.shuffle(candidates)
            got = 0
            for y, x in candidates:
                if got == PER_BIN:
                    break
                if all((int(x) - sx) ** 2 + (int(y) - sy) ** 2 >= 16 ** 2 for sy, sx in selected):
                    selected.append((int(y), int(x)))
                    got += 1
            per_bin.append(got)
        maps.append(dict(map_id=map_id, source_group=f['source_group'], model=f['model'],
                         netcdf_url=f['netcdf_url'], netcdf_sha256=f['netcdf_sha256'],
                         variable=f['grid']['variable'], units=r['units'], vmin=r['lo'], vmax=r['hi'],
                         points_per_bin=per_bin))
        clean.save(out / 'images' / f'{map_id}-clean.png')
        for pi, (y, x) in enumerate(selected):
            px, py = x + 45, y + 45
            value = float(r['a'][r['ri'][y], r['ci'][x]])
            assert value == float(pixels[y, x]) and clean.getpixel((px, py)) == tuple(r['rgb'][y, x])
            full = clean.copy()
            d = ImageDraw.Draw(full)
            d.ellipse((px - 8, py - 8, px + 8, py + 8), outline='white', width=4)
            d.ellipse((px - 7, py - 7, px + 7, py + 7), outline='red', width=3)
            crop = full.copy()
            crop.paste((191, 191, 191), (0, 0, 795, 520))
            region = full.crop((px - 32, py - 32, px + 33, py + 33))
            crop.paste(region.resize((325, 325), Image.Resampling.NEAREST), (397 - 162, 252 - 162))
            assert crop.getpixel((397, 252)) == clean.getpixel((px, py))
            point = f'{map_id}-point{pi:02d}'
            position = (value - r['lo']) / (r['hi'] - r['lo'])
            add(point, map_id, f, r, 'full', ['value', 'position'], full, value, position)
            add(point, map_id, f, r, 'scale5', ['value', 'position'], crop, value, position)
        canvas = np.array(clean)
        canvas[:520] = 191
        bar = canvas[535:570, 95:695]
        x0, y0, x1, y1 = PATCH_BOX
        for k, p in enumerate(PATCHES):
            column = round(599 * p)
            patch = canvas.copy()
            patch[y0:y1, x0:x1] = bar[0, column]
            add(f'{map_id}-patch{k}', map_id, f, r, 'patch', ['position'], Image.fromarray(patch),
                r['lo'] + column / 599 * (r['hi'] - r['lo']), column / 599)
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-dev2', source_manifest_sha256=sha(SOURCE / 'manifest.json'),
        model=MODEL, revision=REVISION, settings=SETTINGS['baseline'], prompts=PROMPTS,
        generation=BASE_GENERATION, max_new_tokens=MAX_NEW_TOKENS, seed=SEED, bins=BINS, per_bin=PER_BIN,
        patches=PATCHES, maps=maps, skipped_maps=skipped, entries=entries))
    table(out / 'answer_key.csv', entries)
    print(f'{len(maps)} maps ({len(skipped)} skipped) from {len({m["source_group"] for m in maps})} groups; '
          f'{len({e["point_id"] for e in entries})} inputs; {len(entries)} calls -> {out}')


def run(dataset, out):
    import importlib.metadata
    import os
    import time
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    from resolution_color_matching import input_record
    if out.exists():
        raise ValueError('Choose new output')
    m = json.loads((dataset / 'manifest.json').read_text())
    assert m['prompts'] == PROMPTS and m['model'] == MODEL and m['revision'] == REVISION
    for e in m['entries']:
        assert sha(ROOT / e['image']) == e['image_sha256']
    out.mkdir(parents=True)
    meta = dict(status='loading', expected_calls=len(m['entries']), manifest_sha256=sha(dataset / 'manifest.json'),
                script_sha256=sha(__file__), model=MODEL, revision=REVISION, job_id=os.getenv('SLURM_JOB_ID'),
                packages={p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'pillow', 'accelerate']})
    dump(out / 'run.json', meta)
    set_seed(SEED)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, **SETTINGS['baseline'])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16, device_map={'': 'cuda'},
        attn_implementation='sdpa').eval()
    with (out / 'responses.jsonl').open('x') as stream:
        for e in m['entries']:
            with Image.open(ROOT / e['image']) as im:
                image = im.convert('RGB')
            inputs, info = input_record(processor, image, PROMPTS[e['prompt_key']])
            record = dict(id=e['id'], **info)
            generated = None
            try:
                inputs = inputs.to(model.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, **BASE_GENERATION, max_new_tokens=MAX_NEW_TOKENS)
                record.update(status='ok', generation_seconds=time.perf_counter() - started,
                              raw_response=processor.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                                                  skip_special_tokens=True)[0])
            except torch.cuda.OutOfMemoryError as error:
                record.update(status='oom', raw_response='', error=str(error))
            finally:
                del inputs, generated
                torch.cuda.empty_cache()
            stream.write(json.dumps(record) + '\n')
            stream.flush()
    meta['status'] = 'finished'
    dump(out / 'run.json', meta)
    evaluate(dataset, out)


def group_stats(rows):
    """Per source group: Spearman (pooled over its maps), position MAE, 0.5-constant and best-constant MAE."""
    out = {}
    for g in sorted({r['source_group'] for r in rows}):
        rs = [r for r in rows if r['source_group'] == g]
        ok = [r for r in rs if r['predicted_position'] is not None]
        truth = [r['reference_position'] for r in rs]
        best = statistics.median(truth)  # oracle constant: best single answer for this group's points
        # Invalid answers count as the worst-case error of 1 colorbar length, so they cannot help.
        err = [abs(r['predicted_position'] - r['reference_position']) if r['predicted_position'] is not None else 1.
               for r in rs]
        out[g] = dict(n=len(rs), valid=len(ok),
                      spearman=spearman([r['reference_position'] for r in ok], [r['predicted_position'] for r in ok]),
                      position_mae=statistics.mean(err),
                      midpoint_constant_mae=statistics.mean(abs(.5 - t) for t in truth),
                      best_constant_mae=statistics.mean(abs(best - t) for t in truth))
    return out


def summarize(rows, rng):
    import numpy as np
    groups = group_stats(rows)
    names = sorted(groups)
    rho = np.array([np.nan if groups[g]['spearman'] is None else groups[g]['spearman'] for g in names])
    mae = np.array([groups[g]['position_mae'] for g in names])
    best = np.array([groups[g]['best_constant_mae'] for g in names])
    mid = np.array([groups[g]['midpoint_constant_mae'] for g in names])
    rho0 = np.nan_to_num(rho, nan=0.)  # undefined (constant answers) counts as no tracking
    idx = rng.integers(0, len(names), (BOOT, len(names)))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    median_rho = float(np.median(rho0))
    return dict(
        n=len(rows), valid=sum(r['predicted_position'] is not None for r in rows), groups_n=len(names),
        median_group_spearman=median_rho, median_group_spearman_ci=ci(np.median(rho0[idx], axis=1)),
        share_groups_spearman_ge_05=float(np.mean(rho0 >= .5)), groups_spearman_undefined=int(np.isnan(rho).sum()),
        position_mae=float(mae.mean()), position_mae_ci=ci(mae[idx].mean(axis=1)),
        midpoint_constant_mae=float(mid.mean()), best_constant_mae=float(best.mean()),
        mae_minus_best_constant_ci=ci((mae - best)[idx].mean(axis=1)),
        tracks_target=bool(median_rho >= .5 and mae.mean() < best.mean()),
        on_tick=sum(r['tick'] is not None for r in rows), groups=groups)


def evaluate(dataset, out):
    import numpy as np
    m = json.loads((dataset / 'manifest.json').read_text())
    meta = json.loads((out / 'run.json').read_text())
    assert meta['manifest_sha256'] == sha(dataset / 'manifest.json')
    raw = [json.loads(line) for line in (out / 'responses.jsonl').read_text().splitlines() if line.strip()]
    byid = {r['id']: r for r in raw}
    assert len(byid) == len(raw) and set(byid) <= {e['id'] for e in m['entries']}
    rows = []
    for e in m['entries']:
        row = score(e, byid.get(e['id'], {}))
        row.update(map_id=e['map_id'], model=e['model'])
        rows.append(row)
    table(out / 'answers.csv', rows)
    rng = np.random.default_rng(SEED)
    summary = {c: summarize([r for r in rows if r['condition'] == c], rng) for c in CONDITIONS}
    dump(out / 'summary.json', summary)
    for c, s in summary.items():
        print(f"{c:16s} valid {s['valid']}/{s['n']}  median rho {s['median_group_spearman']:.2f} "
              f"(groups>=.5: {s['share_groups_spearman_ge_05']:.0%})  MAE {s['position_mae']:.3f} "
              f"vs best-const {s['best_constant_mae']:.3f} / 0.5 {s['midpoint_constant_mae']:.3f}  "
              f"on-tick {s['on_tick']}  tracks={s['tracks_target']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.mode == 'prepare':
        prepare(args.dataset)
    elif args.output is None:
        p.error('--output required')
    elif args.mode == 'run':
        run(args.dataset, args.output)
    else:
        evaluate(args.dataset, args.output)
