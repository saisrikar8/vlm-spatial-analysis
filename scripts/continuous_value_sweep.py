#!/usr/bin/env python3
"""Development sweep: zoom, context, resolution and colorbar tick count, each with three prompts.

Protocol: docs/continuous-value-sweep-protocol.md. Dev2 maps only (one per source group, one point per
colorbar fifth). Rendering reuses continuous_value_dev2.render; the 5-tick images must equal dev2's.
"""
import argparse
import json
import math
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import PROMPT as V1_PROMPT, SETTINGS, number
from continuous_value_diagnostic import MAP_TARGET, BASE_GENERATION, position_prompt
import continuous_value_dev2 as dev2

DEV2 = ROOT / 'experiments/continuous-value-dev2'
DATASET = ROOT / 'experiments/continuous-value-sweep'
EXACT = (' The printed tick labels are only reference marks. Do not answer with a tick label unless the target '
         'color is exactly at that tick. Interpolate between the neighboring ticks and give your most exact estimate.')
assert V1_PROMPT.count(' Return only') == 1
PROMPTS = {'value': V1_PROMPT, 'value_exact': V1_PROMPT.replace(' Return only', EXACT + ' Return only'),
           'position': position_prompt(MAP_TARGET)}
SCALES = [1, 2, 3, 4, 5, 6, 7, 8]
CONTEXTS = [33, 65, 97, 129, 193, 257, 385]
TICKS = [2, 3, 5, 7, 9, 11]
PX_PER_TOKEN = 28 * 28
RESOLUTIONS = {'tok80': 80, 'tok160': 160, 'tok320': 320, 'native': None, 'tok1280': 1280, 'tok2560': 2560}
GRAY = (191, 191, 191)
MAX_NEW_TOKENS = 24
SEED = 20261129
BINS = 5


def processor_settings(key):
    tokens = RESOLUTIONS[key]
    return SETTINGS['baseline'] if tokens is None else dict(min_pixels=tokens * PX_PER_TOKEN, max_pixels=tokens * PX_PER_TOKEN)


def colorbar(clean, lo, hi, units, n, font):
    """Redraw the dev2 colorbar with n evenly spaced ticks (n=5 reproduces dev2 exactly)."""
    import numpy as np
    from PIL import Image, ImageDraw
    from matplotlib import colormaps
    im = clean.copy()
    im.paste((255, 255, 255), (0, 525, 795, 625))
    draw = ImageDraw.Draw(im)
    gradient = np.tile(np.round(colormaps['viridis'](np.linspace(0, 1, 600))[:, :3] * 255).astype('uint8'), (35, 1, 1))
    im.paste(Image.fromarray(gradient), (95, 535))
    for t in np.linspace(0, 1, n):
        x = round(95 + 599 * t)
        draw.line((x, 570, x, 576), fill='black', width=1)
        draw.text((x, 590), f'{lo + t * (hi - lo):.3g}', fill='black', font=font, anchor='mm')
    draw.text((395, 615), units, fill='black', font=font, anchor='mm')
    return im


def mark(clean, px, py):
    from PIL import ImageDraw
    im = clean.copy()
    d = ImageDraw.Draw(im)
    d.ellipse((px - 8, py - 8, px + 8, py + 8), outline='white', width=4)
    d.ellipse((px - 7, py - 7, px + 7, py + 7), outline='red', width=3)
    return im


def zoom(full, px, py, s):
    """The 65x65 window around the target, enlarged s times and centered on (397, 252); map area gray."""
    from PIL import Image
    im = full.copy()
    im.paste(GRAY, (0, 0, 795, 520))
    w = 65 * s
    region = full.crop((px - 32, py - 32, px + 33, py + 33)).resize((w, w), Image.Resampling.NEAREST)
    im.paste(region, (397 - w // 2, 252 - w // 2))
    return im


def context(full, px, py, size):
    """The size x size window at its native position; the rest of the map area gray (as v1)."""
    im = full.copy()
    im.paste(GRAY, (0, 0, 795, 520))
    half = size // 2
    box = (max(45, px - half), max(45, py - half), min(795, px + half + 1), min(420, py + half + 1))
    im.paste(full.crop(box), box[:2])
    return im


def select_points(entries):
    """One map per source group (first covering all fifths, else most fifths), one point per fifth (lowest index)."""
    points = {}
    for e in entries:
        if e['input'] == 'full' and e['prompt_kind'] == 'value':
            points[e['point_id']] = e
    by_map = {}
    for p in points.values():
        by_map.setdefault(p['map_id'], []).append(p)
    chosen = []
    for g in sorted({p['source_group'] for p in points.values()}):
        maps = sorted(m for m, ps in by_map.items() if ps[0]['source_group'] == g)
        cover = {m: {min(int(p['reference_position'] * BINS), BINS - 1) for p in by_map[m]} for m in maps}
        best = max(maps, key=lambda m: (len(cover[m]), -maps.index(m)))
        for b in sorted(cover[best]):
            chosen.append(min((p for p in by_map[best] if min(int(p['reference_position'] * BINS), BINS - 1) == b),
                              key=lambda p: p['point_id']))
    return chosen


def variants(clean, r, px, py, font):
    """All images for one point: name -> (image, ticks)."""
    full = mark(clean, px, py)
    out = {f'zoom{s}': (zoom(full, px, py, s), 5) for s in SCALES}
    out.update({f'context{c}': (context(full, px, py, c), 5) for c in CONTEXTS})
    out['full'] = (full, 5)
    for n in TICKS:  # every tick count, 5 included, is redrawn so the tick factor shares one text renderer
        fn = mark(colorbar(clean, r['lo'], r['hi'], r['units'], n, font), px, py)
        out[f'full-t{n}'] = (fn, n)
        out[f'zoom5-t{n}'] = (zoom(fn, px, py, 5), n)
    for name, (im, _) in out.items():
        assert im.getpixel((397, 252) if name.startswith('zoom') else (px, py)) == clean.getpixel((px, py)), name
    return out


def prepare(out):
    import numpy as np
    from PIL import Image, ImageFont
    from shapely.geometry import shape
    from shapely.ops import unary_union
    from shapely import contains_xy
    from continuous_value import LAND_SHA256
    from continuous_value_filled import marker_center
    if out.exists():
        raise ValueError(f'{out} exists; use a new versioned path')
    land_path = ROOT / 'data/geography/ne_110m_land.geojson'
    assert sha(land_path) == LAND_SHA256
    land = unary_union([shape(g['geometry']) for g in json.loads(land_path.read_text())['features']])
    pxlon = -180 + (np.arange(750) + .5) * 360 / 750
    pxlat = 90 - (np.arange(375) + .5) * 180 / 375
    xx, yy = np.meshgrid(pxlon, pxlat)
    land_pixels = contains_xy(land, xx, yy)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 19)
    d2 = json.loads((DEV2 / 'manifest.json').read_text())
    figures = sorted(json.loads((dev2.SOURCE / 'manifest.json').read_text())['figures'],
                     key=lambda f: (f['source_group'], f['model']))
    maps = {m['map_id']: m for m in d2['maps']}
    chosen = select_points(d2['entries'])
    (out / 'images').mkdir(parents=True)
    entries, rendered = [], {}
    for p in chosen:
        mid = p['map_id']
        if mid not in rendered:
            f = figures[int(mid[3:])]
            assert f['netcdf_sha256'] == maps[mid]['netcdf_sha256']
            r = dev2.render(f, land_pixels, pxlat, pxlon, font)
            # dev2's saved canvas is the base: its map pixels must equal a fresh render (only text antialiasing
            # differs across Pillow builds), so zoom/context/resolution images match dev2 byte for byte.
            with Image.open(DEV2 / 'images' / f'{mid}-clean.png') as im:
                saved = im.convert('RGB')
            assert saved.crop((45, 45, 795, 420)).tobytes() == r['clean'].crop((45, 45, 795, 420)).tobytes(), mid
            r['clean'] = saved
            rendered[mid] = r
        r = rendered[mid]
        with Image.open(ROOT / p['image']) as im:
            dev2_full = im.convert('RGB')
        px, py = marker_center(r['clean'], dev2_full)
        assert float(r['pixels'][py - 45, px - 45]) == p['reference']
        ims = variants(r['clean'], r, px, py, font)
        assert ims['full'][0].tobytes() == dev2_full.tobytes()
        with Image.open(DEV2 / 'images' / f"{p['point_id']}-scale5.png") as im:
            assert ims['zoom5'][0].tobytes() == im.convert('RGB').tobytes()
        pid = p['point_id']
        for name, (im, n) in ims.items():
            path = out / 'images' / f'{pid}-{name}.png'
            im.save(path)
            digest = sha(path)
            for res in (RESOLUTIONS if name == 'full' else ['native']):
                for prompt in PROMPTS:
                    entries.append(dict(
                        id=f'{pid}-{name}@{res}-{prompt}', point_id=pid, map_id=mid, source_group=p['source_group'],
                        variant=name, resolution=res, ticks=n, prompt_key=prompt, x=px, y=py,
                        image=str(path.relative_to(ROOT)), image_sha256=digest, reference=p['reference'],
                        reference_position=p['reference_position'], vmin=p['vmin'], vmax=p['vmax'], units=p['units']))
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-sweep', dev2_manifest_sha256=sha(DEV2 / 'manifest.json'), model=MODEL,
        revision=REVISION, prompts=PROMPTS, resolutions={k: processor_settings(k) for k in RESOLUTIONS},
        scales=SCALES, contexts=CONTEXTS, ticks=TICKS, generation=BASE_GENERATION, max_new_tokens=MAX_NEW_TOKENS,
        seed=SEED, entries=entries))
    table(out / 'answer_key.csv', entries)
    print(f'{len(rendered)} maps, {len(chosen)} points, {len(entries)} calls -> {out}')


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
    processors = {k: AutoProcessor.from_pretrained(MODEL, revision=REVISION, **processor_settings(k)) for k in RESOLUTIONS}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16, device_map={'': 'cuda'},
        attn_implementation='sdpa').eval()
    with (out / 'responses.jsonl').open('x') as stream:
        for e in m['entries']:
            with Image.open(ROOT / e['image']) as im:
                image = im.convert('RGB')
            processor = processors[e['resolution']]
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


def score(e, r):
    raw = r.get('raw_response', '') if r.get('status') == 'ok' else ''
    w = e['vmax'] - e['vmin']
    v = number(raw)
    if e['prompt_key'] == 'position':
        position, value = v, None if v is None else e['vmin'] + v * w
        tick = next((i for i in range(e['ticks']) if v is not None and math.isclose(v, i / (e['ticks'] - 1), abs_tol=1e-9)), None)
    else:
        value, position = v, None if v is None else (v - e['vmin']) / w
        ticks = [e['vmin'] + i / (e['ticks'] - 1) * w for i in range(e['ticks'])]
        tick = next((i for i, t in enumerate(ticks) if v is not None and (
            math.isclose(v, float(f'{t:.3g}'), rel_tol=1e-9, abs_tol=1e-12) or math.isclose(v, t, rel_tol=1e-6))), None)
    return dict(id=e['id'], point_id=e['point_id'], map_id=e['map_id'], source_group=e['source_group'],
                variant=e['variant'], resolution=e['resolution'], ticks=e['ticks'], prompt_key=e['prompt_key'],
                reference=e['reference'], reference_position=e['reference_position'], predicted_value=value,
                predicted_position=position, valid=position is not None, tick=tick,
                visual_tokens=r.get('visual_tokens'), raw_response=raw, status=r.get('status', 'missing'))


def factor_levels():
    """factor -> [(level label, variant, resolution)]"""
    return {
        'zoom': [(str(s), f'zoom{s}', 'native') for s in SCALES],
        'context': [(str(c), f'context{c}', 'native') for c in CONTEXTS] + [('full', 'full', 'native')],
        'resolution': [(k, 'full', k) for k in RESOLUTIONS],
        'ticks_full': [(str(n), f'full-t{n}', 'native') for n in TICKS],
        'ticks_zoom5': [(str(n), f'zoom5-t{n}', 'native') for n in TICKS],
    }


def r2(rows):
    import numpy as np
    ok = [r for r in rows if r['predicted_position'] is not None]
    t = np.array([r['reference_position'] for r in ok])
    p = np.array([r['predicted_position'] for r in ok])
    ss = ((t - t.mean()) ** 2).sum()
    return dict(r2_identity=float(1 - ((p - t) ** 2).sum() / ss),
                r2_pearson=float(np.corrcoef(t, p)[0, 1] ** 2) if p.std() > 0 else 0.)


def evaluate(dataset, out):
    import numpy as np
    m = json.loads((dataset / 'manifest.json').read_text())
    meta = json.loads((out / 'run.json').read_text())
    assert meta['manifest_sha256'] == sha(dataset / 'manifest.json')
    raw = [json.loads(line) for line in (out / 'responses.jsonl').read_text().splitlines() if line.strip()]
    byid = {r['id']: r for r in raw}
    assert len(byid) == len(raw) and set(byid) <= {e['id'] for e in m['entries']}
    rows = [score(e, byid.get(e['id'], {})) for e in m['entries']]
    table(out / 'answers.csv', rows)
    rng = np.random.default_rng(SEED)
    index = {}
    for r in rows:
        index.setdefault((r['variant'], r['resolution'], r['prompt_key']), []).append(r)
    summary = {}
    for factor, levels in factor_levels().items():
        summary[factor] = {}
        for label, variant, res in levels:
            summary[factor][label] = {}
            for prompt in PROMPTS:
                rs = index[(variant, res, prompt)]
                s = dev2.summarize(rs, rng)
                s.pop('groups')
                s.update(r2(rs), on_tick_share=s['on_tick'] / len(rs),
                         visual_tokens=sorted({r['visual_tokens'] for r in rs if r['visual_tokens']}))
                summary[factor][label][prompt] = s
    dump(out / 'summary.json', summary)
    for factor, levels in summary.items():
        print(f'== {factor}')
        for label, ps in levels.items():
            print(f'  {label:8s} ' + '  '.join(
                f"{p}: MAE {s['position_mae']:.3f} ρ {s['median_group_spearman']:+.2f} R² {s['r2_identity']:+.2f} "
                f"tick {s['on_tick_share']:.0%} valid {s['valid']}/{s['n']}" for p, s in ps.items()))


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
