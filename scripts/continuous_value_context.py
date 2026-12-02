#!/usr/bin/env python3
"""Context removal on the dev2 points: filled target on gray, whole window in the target color, plain patch.

Protocol: docs/continuous-value-context-protocol.md. Built from the filled-marker manifest (target pixel
and color per point), so points, colorbars and references are exactly those of dev2. Development only.
"""
import argparse
import json
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import SETTINGS
from continuous_value_diagnostic import MAP_TARGET, PATCH_TARGET, PATCH_BOX, BASE_GENERATION, position_prompt, score
import continuous_value_dev2 as dev2
import continuous_value_filled as filled

FILLED = ROOT / 'experiments/continuous-value-filled'
DEV2 = ROOT / 'experiments/continuous-value-dev2'
DATASET = ROOT / 'experiments/continuous-value-context'
PROMPTS = {'center': position_prompt(MAP_TARGET), 'patch': position_prompt(PATCH_TARGET)}
CONDITIONS = ['scale5-isolated', 'scale5-uniform', 'patch-target']
GRAY = (191, 191, 191)
SEED = 20261122


def blank(clean):
    """The dev2 canvas with the map area painted gray; the colorbar below y=520 is untouched."""
    im = clean.copy()
    im.paste(GRAY, (0, 0, 795, 520))
    return im


def rings(im, px, py):
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    d.ellipse((px - 8, py - 8, px + 8, py + 8), outline='white', width=4)
    d.ellipse((px - 7, py - 7, px + 7, py + 7), outline='red', width=3)


def isolated(clean, px, py, color):
    """Filled disk and rings on gray, then the dev2 5x crop."""
    from PIL import ImageDraw
    full = blank(clean)
    r = filled.FILL_RADIUS
    ImageDraw.Draw(full).ellipse((px - r, py - r, px + r, py + r), fill=color)
    rings(full, px, py)
    return filled.scale5(full, px, py)


def uniform(clean, px, py, color):
    """The whole 65x65 crop window in the target color, rings on top, then the dev2 5x crop."""
    full = blank(clean)
    full.paste(color, (px - 32, py - 32, px + 33, py + 33))
    rings(full, px, py)
    return filled.scale5(full, px, py)


def patch(clean, color):
    """The dev2 plain patch layout, painted the target color."""
    im = blank(clean)
    im.paste(color, PATCH_BOX)
    return im


def prepare(out):
    from PIL import Image
    m = json.loads((FILLED / 'manifest.json').read_text())
    (out / 'images').mkdir(parents=True)
    entries = []
    for e in [e for e in m['entries'] if e['condition'] == 'scale5-filled-center']:
        px, py = e['center_xy']
        color = tuple(e['fill_rgb'])
        with Image.open(DEV2 / 'images' / f"{e['map_id']}-clean.png") as im:
            clean = im.convert('RGB')
        assert clean.getpixel((px, py)) == color
        for cond, im, key in (('scale5-isolated', isolated(clean, px, py, color), 'center'),
                              ('scale5-uniform', uniform(clean, px, py, color), 'center'),
                              ('patch-target', patch(clean, color), 'patch')):
            assert im.getpixel((397, 252)) == color and im.getpixel((100, 600)) == clean.getpixel((100, 600))
            path = out / 'images' / f"{e['point_id']}-{cond}.png"
            im.save(path)
            entries.append(dict(
                id=f"{e['point_id']}-{cond}", point_id=e['point_id'], map_id=e['map_id'],
                source_group=e['source_group'], model=e['model'], condition=cond, input=cond,
                prompt_kind='position', prompt_key=key, image=str(path.relative_to(ROOT)), image_sha256=sha(path),
                reference=e['reference'], reference_position=e['reference_position'], vmin=e['vmin'],
                vmax=e['vmax'], units=e['units'], center_xy=[px, py], fill_rgb=list(color),
                dev2_id=f"{e['point_id']}-scale5-filled-center"))
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-context', filled_manifest_sha256=sha(FILLED / 'manifest.json'),
        model=MODEL, revision=REVISION, settings=SETTINGS['baseline'], prompts=PROMPTS,
        generation=BASE_GENERATION, max_new_tokens=filled.MAX_NEW_TOKENS, seed=SEED,
        fill_radius=filled.FILL_RADIUS, entries=entries))
    table(out / 'answer_key.csv', entries)
    print(f'{len(entries)} calls -> {out}')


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
                    generated = model.generate(**inputs, **BASE_GENERATION, max_new_tokens=m['max_new_tokens'])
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


def evaluate(dataset, out, baseline=None):
    """baseline: the filled run's answers.csv; paired comparison is against scale5-filled-center."""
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
            if r['condition'] == 'scale5-filled-center':
                p = r['predicted_position']
                base[r['id']] = dict(predicted_position=None if p in ('', 'None') else float(p),
                                     reference_position=float(r['reference_position']))
        for c in CONDITIONS:
            summary[c]['vs_filled_center'] = filled.compare([r for r in rows if r['condition'] == c], base, rng)
    dump(out / ('summary.json' if baseline is None else 'summary_vs_filled.json'), summary)
    for c, s in summary.items():
        x = s.get('vs_filled_center')
        print(f"{c:16s} valid {s['valid']}/{s['n']}  median rho {s['median_group_spearman']:.2f}  "
              f"MAE {s['position_mae']:.3f} vs best-const {s['best_constant_mae']:.3f}  tracks={s['tracks_target']}"
              + (f"  dMAE {x['paired_mae_change']:+.3f} {[round(v, 3) for v in x['paired_mae_change_ci']]}"
                 f"  top-fifth median {x['top_fifth_median_answer']}  by fifth {x['median_answer_by_fifth']}"
                 if x else ''))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--output', type=Path)
    p.add_argument('--baseline', type=Path, help='filled run answers.csv for the paired comparison (evaluate only)')
    args = p.parse_args()
    if args.mode == 'prepare':
        prepare(args.dataset)
    elif args.output is None:
        p.error('--output required')
    elif args.mode == 'run':
        run(args.dataset, args.output)
    else:
        evaluate(args.dataset, args.output, args.baseline)
