#!/usr/bin/env python3
"""Filled-marker run on the dev2 points: the marker's hole is filled with the target pixel's own color.

Protocol: docs/continuous-value-filled-protocol.md. Inputs are built from the dev2 clean images, so maps,
points, colorbars and references are exactly those of dev2 (job 41624999). Development only.
"""
import argparse
import json
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import SETTINGS
from continuous_value_diagnostic import MAP_TARGET, BASE_GENERATION, position_prompt, score
import continuous_value_dev2 as dev2

DEV2 = ROOT / 'experiments/continuous-value-dev2'
DATASET = ROOT / 'experiments/continuous-value-filled'
INSIDE_TARGET = ('the solid color filling the inside of the red circular marker '
                 '(ignore the red and white ring itself)')
PROMPTS = {'center': position_prompt(MAP_TARGET), 'inside': position_prompt(INSIDE_TARGET)}
CONDITIONS = ['scale5-filled-center', 'scale5-filled-inside', 'full-filled-inside']
FILL_RADIUS = 5
MAX_NEW_TOKENS = dev2.MAX_NEW_TOKENS
SEED = 20261121


def draw_filled(clean, px, py):
    """Fill the marker hole with the target pixel's color, then draw the dev2 rings on top."""
    from PIL import ImageDraw
    im = clean.copy()
    color = clean.getpixel((px, py))
    d = ImageDraw.Draw(im)
    d.ellipse((px - FILL_RADIUS, py - FILL_RADIUS, px + FILL_RADIUS, py + FILL_RADIUS), fill=color)
    d.ellipse((px - 8, py - 8, px + 8, py + 8), outline='white', width=4)
    d.ellipse((px - 7, py - 7, px + 7, py + 7), outline='red', width=3)
    assert im.getpixel((px, py)) == color
    return im, color


def scale5(full, px, py):
    """The dev2 5x crop layout."""
    from PIL import Image
    crop = full.copy()
    crop.paste((191, 191, 191), (0, 0, 795, 520))
    region = full.crop((px - 32, py - 32, px + 33, py + 33))
    crop.paste(region.resize((325, 325), Image.Resampling.NEAREST), (397 - 162, 252 - 162))
    return crop


def marker_center(clean, marked):
    """Recover the target pixel from where dev2 drew its marker (bounding box is px-8..px+8)."""
    from PIL import ImageChops
    x0, y0, x1, y1 = ImageChops.difference(clean, marked).getbbox()
    assert (x1 - x0, y1 - y0) == (17, 17), (x0, y0, x1, y1)
    return x0 + 8, y0 + 8


def prepare(out):
    from PIL import Image
    m = json.loads((DEV2 / 'manifest.json').read_text())
    (out / 'images').mkdir(parents=True)
    entries = []
    points = [e for e in m['entries'] if e['condition'] == 'full-position']
    for e in points:
        assert sha(ROOT / e['image']) == e['image_sha256']
        with Image.open(DEV2 / 'images' / f"{e['map_id']}-clean.png") as im:
            clean = im.convert('RGB')
        with Image.open(ROOT / e['image']) as im:
            px, py = marker_center(clean, im.convert('RGB'))
        full, color = draw_filled(clean, px, py)
        crop = scale5(full, px, py)
        assert crop.getpixel((397, 252)) == color
        for kind, im, prompts in (('full-filled', full, ['inside']), ('scale5-filled', crop, ['center', 'inside'])):
            path = out / 'images' / f"{e['point_id']}-{kind}.png"
            im.save(path)
            for p in prompts:
                entries.append(dict(
                    id=f"{e['point_id']}-{kind}-{p}", point_id=e['point_id'], map_id=e['map_id'],
                    source_group=e['source_group'], model=e['model'], condition=f'{kind}-{p}', input=kind,
                    prompt_kind='position', prompt_key=p, image=str(path.relative_to(ROOT)), image_sha256=sha(path),
                    reference=e['reference'], reference_position=e['reference_position'], vmin=e['vmin'],
                    vmax=e['vmax'], units=e['units'], center_xy=[px, py], fill_rgb=list(color),
                    dev2_id=f"{e['point_id']}-scale5-position"))
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-filled', dev2_manifest_sha256=sha(DEV2 / 'manifest.json'),
        model=MODEL, revision=REVISION, settings=SETTINGS['baseline'], prompts=PROMPTS,
        generation=BASE_GENERATION, max_new_tokens=MAX_NEW_TOKENS, seed=SEED, fill_radius=FILL_RADIUS,
        entries=entries))
    table(out / 'answer_key.csv', entries)
    print(f'{len(points)} points; {len(entries)} calls -> {out}')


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


def fifth(t):
    return min(int(t * 5), 4)


def compare(rows, base, rng):
    """Paired change in group-equal MAE vs dev2 scale5-position on the same points, plus bright-end reading."""
    import numpy as np
    err = lambda r: abs(r['predicted_position'] - r['reference_position']) if r['predicted_position'] is not None else 1.
    groups = sorted({r['source_group'] for r in rows})
    diff = np.array([np.mean([err(r) - err(base[r['dev2_id']]) for r in rows if r['source_group'] == g])
                     for g in groups])
    idx = rng.integers(0, len(groups), (dev2.BOOT, len(groups)))
    by_fifth = [[r['predicted_position'] for r in rows
                 if fifth(r['reference_position']) == k and r['predicted_position'] is not None] for k in range(5)]
    return dict(paired_mae_change=float(diff.mean()),
                paired_mae_change_ci=[float(np.percentile(diff[idx].mean(1), q)) for q in (2.5, 97.5)],
                top_fifth_median_answer=float(np.median(by_fifth[4])) if by_fifth[4] else None,
                top_two_fifths_mae=float(np.mean([err(r) for r in rows if fifth(r['reference_position']) >= 3])),
                median_answer_by_fifth=[float(np.median(v)) if v else None for v in by_fifth])


def evaluate(dataset, out, baseline=None):
    import csv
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
        row.update(map_id=e['map_id'], model=e['model'], dev2_id=e['dev2_id'])
        rows.append(row)
    table(out / 'answers.csv', rows)
    rng = np.random.default_rng(SEED)
    summary = {c: dev2.summarize([r for r in rows if r['condition'] == c], rng) for c in CONDITIONS}
    if baseline is not None:
        base = {}
        for r in csv.DictReader(open(baseline)):
            if r['condition'] == 'scale5-position':
                p = r['predicted_position']
                base[r['id']] = dict(predicted_position=None if p in ('', 'None') else float(p),
                                     reference_position=float(r['reference_position']))
        for c in CONDITIONS:
            summary[c]['vs_dev2_scale5_position'] = compare([r for r in rows if r['condition'] == c], base, rng)
    dump(out / ('summary.json' if baseline is None else 'summary_vs_dev2.json'), summary)
    for c, s in summary.items():
        x = s.get('vs_dev2_scale5_position')
        print(f"{c:22s} valid {s['valid']}/{s['n']}  median rho {s['median_group_spearman']:.2f}  "
              f"MAE {s['position_mae']:.3f} vs best-const {s['best_constant_mae']:.3f}  tracks={s['tracks_target']}"
              + (f"  dMAE {x['paired_mae_change']:+.3f} {[round(v, 3) for v in x['paired_mae_change_ci']]}"
                 f"  top-fifth median {x['top_fifth_median_answer']}" if x else ''))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--output', type=Path)
    p.add_argument('--baseline', type=Path, help='dev2 answers.csv for the paired comparison (evaluate only)')
    args = p.parse_args()
    if args.mode == 'prepare':
        prepare(args.dataset)
    elif args.output is None:
        p.error('--output required')
    elif args.mode == 'run':
        run(args.dataset, args.output)
    else:
        evaluate(args.dataset, args.output, args.baseline)
