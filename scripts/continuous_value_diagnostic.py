#!/usr/bin/env python3
"""Development-only diagnostic: does the model use the target color when reading a colorbar?

Protocol: docs/continuous-value-diagnostic-protocol.md. Inputs (full map, 5x crop, plain patch)
x prompts (value, position, steps) on the 40 development points of continuous-value-v1.
"""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import PROMPT as V1_PROMPT, SETTINGS, number

SOURCE = ROOT / 'experiments/continuous-value-v1'
DATASET = ROOT / 'experiments/continuous-value-diagnostic-v1'
PATCH_BOX = (235, 90, 560, 415)  # x0, y0, x1, y1 of the 5x crop area on the 795x625 canvas
TICK_POSITIONS = [0, .25, .5, .75, 1]
PATCHES_PER_MAP = 20

MAP_TARGET = ('the single map pixel at the EXACT CENTER of the red circular marker, underneath the '
              'marker, before the marker was drawn. Do not average the circle, choose its most common '
              'color, or use the marker outline color')
PATCH_TARGET = 'the color of the large plain square above the colorbar'


def position_prompt(target):
    return (f'Find the target color: {target}. Locate where that color appears along the continuous '
            'colorbar at the bottom. Report its position as a fraction of the colorbar length, from 0 '
            'at the left end to 1 at the right end. Return only one number between 0 and 1, with no '
            'explanation.')


def steps_prompt(target):
    return (f'Find the target color: {target}. Answer in exactly three lines:\n'
            'Color: <a short description of the target color>\n'
            'Position: <where that color appears along the continuous colorbar at the bottom, as a '
            'number from 0 at the left end to 1 at the right end>\n'
            "Value: <the numerical value in the colorbar's units; estimate between ticks when needed>")


PROMPTS = {
    'full': dict(value=V1_PROMPT, position=position_prompt(MAP_TARGET), steps=steps_prompt(MAP_TARGET)),
    'scale5': dict(value=V1_PROMPT, position=position_prompt(MAP_TARGET), steps=steps_prompt(MAP_TARGET)),
    'patch': dict(
        value=('Read the numerical value of the color of the large plain square using the continuous '
               'colorbar at the bottom. Estimate between colorbar ticks when needed. Return only one '
               "numerical value in the colorbar's units, with no explanation."),
        position=position_prompt(PATCH_TARGET), steps=steps_prompt(PATCH_TARGET)),
}
CONDITIONS = [f'{i}-{p}' for i in ('full', 'scale5', 'patch') for p in ('value', 'position', 'steps')]
BASE_GENERATION = dict(do_sample=False, num_beams=1, repetition_penalty=1., use_cache=True)
MAX_NEW_TOKENS = dict(value=24, position=24, steps=96)
NUM = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'


def parse_steps(text):
    """Return (value, position) from the last 'Value:' / 'Position:' lines; None where invalid."""
    value = position = None
    for line in text.splitlines():
        m = re.fullmatch(rf'\s*\**\s*Value\s*\**\s*:\s*\**\s*({NUM})(?:\s+[^\d\s].*)?\s*', line)
        if m:
            value = number(m.group(1))
        m = re.fullmatch(rf'\s*\**\s*Position\s*\**\s*:\s*\**\s*({NUM})\s*\**\s*', line)
        if m:
            position = number(m.group(1))
    return value, position


def on_tick(value, vmin, vmax):
    """Index of the tick whose printed label (3 significant figures) or exact value equals value."""
    for i, t in enumerate(vmin + p * (vmax - vmin) for p in TICK_POSITIONS):
        if math.isclose(value, float(f'{t:.3g}'), rel_tol=1e-9) or math.isclose(value, t, rel_tol=1e-6):
            return i
    return None


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return statistics.correlation(ranks(x), ranks(y))


def prepare(out):
    import numpy as np
    from PIL import Image
    if out.exists():
        raise ValueError(f'{out} exists; use a new versioned path')
    source = json.loads((SOURCE / 'manifest.json').read_text())
    by = {(e['point_id'], e['case']): e for e in source['entries']}
    points = sorted({e['point_id'] for e in source['entries'] if e['split'] == 'development'})
    (out / 'images').mkdir(parents=True)
    entries = []

    def add(point, base, kind, image, reference, position, rgb):
        for prompt in ('value', 'position', 'steps'):
            entries.append(dict(
                id=f'{point}-{kind}-{prompt}', point_id=point, source_group=base['source_group'],
                source_id=base['source_id'], condition=f'{kind}-{prompt}', input=kind, prompt_kind=prompt,
                image=str(image.relative_to(ROOT)), image_sha256=sha(image), reference=reference,
                vmin=base['vmin'], vmax=base['vmax'], units=base['units'], reference_position=position,
                reference_rgb=[int(c) for c in rgb]))

    # Map inputs: the existing development points and images, unchanged.
    for point in points:
        full, crop = by[(point, 'full_baseline')], by[(point, 'scale_5x')]
        for e in (full, crop):
            assert sha(SOURCE / e['image']) == e['image_sha256']
        position = (full['reference'] - full['vmin']) / (full['vmax'] - full['vmin'])
        add(point, full, 'full', SOURCE / full['image'], full['reference'], position, full['reference_rgb'])
        add(point, full, 'scale5', SOURCE / crop['image'], full['reference'], position, full['reference_rgb'])

    # Patch inputs: colors sampled from each development colorbar at PATCHES_PER_MAP evenly spaced columns.
    # Gradient column i (of 600, starting at x=95) is colormap position i/599, so the reference is exact.
    for source_id in sorted({by[(p, 'full_baseline')]['source_id'] for p in points}):
        base = next(by[(p, 'scale_5x')] for p in points if by[(p, 'scale_5x')]['source_id'] == source_id)
        canvas = np.array(Image.open(SOURCE / base['image']).convert('RGB'))
        assert canvas.shape == (625, 795, 3)
        x0, y0, x1, y1 = PATCH_BOX
        assert (canvas[y0 - 1, x0 - 1] == canvas[0, 0]).all() and (canvas[y1, x1] == canvas[0, 0]).all()
        bar = canvas[535:570, 95:695]
        assert (bar == bar[0]).all(), 'colorbar rows differ; layout changed'
        for k in range(PATCHES_PER_MAP):
            column = round(599 * (k + .5) / PATCHES_PER_MAP)
            position = column / 599
            patch = canvas.copy()
            patch[y0:y1, x0:x1] = bar[0, column]
            path = out / 'images' / f'{source_id}-patch{k:02d}.png'
            Image.fromarray(patch).save(path)
            add(f'{source_id}-patch{k:02d}', base, 'patch', path,
                base['vmin'] + position * (base['vmax'] - base['vmin']), position, bar[0, column])
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-diagnostic-v1', source_manifest_sha256=sha(SOURCE / 'manifest.json'),
        model=MODEL, revision=REVISION, settings=SETTINGS['baseline'], prompts=PROMPTS,
        generation=BASE_GENERATION, max_new_tokens=MAX_NEW_TOKENS, patch_box=PATCH_BOX, entries=entries))
    print(f'{len(entries)} entries, {len(points)} points -> {out}')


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
    assert m['source_manifest_sha256'] == sha(SOURCE / 'manifest.json')
    for e in m['entries']:
        assert sha(ROOT / e['image']) == e['image_sha256']
    out.mkdir(parents=True)
    meta = dict(status='loading', expected_calls=len(m['entries']), manifest_sha256=sha(dataset / 'manifest.json'),
                script_sha256=sha(__file__), model=MODEL, revision=REVISION, job_id=os.getenv('SLURM_JOB_ID'),
                packages={p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'pillow', 'accelerate']})
    dump(out / 'run.json', meta)
    set_seed(20261119)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, **SETTINGS['baseline'])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16, device_map={'': 'cuda'},
        attn_implementation='sdpa').eval()
    with (out / 'responses.jsonl').open('x') as stream:
        for e in m['entries']:
            with Image.open(ROOT / e['image']) as im:
                image = im.convert('RGB')
            inputs, info = input_record(processor, image, PROMPTS[e['input']][e['prompt_kind']])
            record = dict(id=e['id'], **info)
            generated = None
            try:
                inputs = inputs.to(model.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, **BASE_GENERATION,
                                               max_new_tokens=MAX_NEW_TOKENS[e['prompt_kind']])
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
            print(e['id'], record['status'], flush=True)
    meta['status'] = 'finished'
    dump(out / 'run.json', meta)
    evaluate(dataset, out)


def score(e, r):
    raw = r.get('raw_response', '') if r.get('status') == 'ok' else ''
    width = e['vmax'] - e['vmin']
    stated = None
    if e['prompt_kind'] == 'steps':
        value, stated = parse_steps(raw)
        position = None if value is None else (value - e['vmin']) / width
    elif e['prompt_kind'] == 'value':
        value = number(raw)
        position = None if value is None else (value - e['vmin']) / width
    else:
        value, position = None, number(raw)
    if e['prompt_kind'] == 'position':
        tick = next((i for i, t in enumerate(TICK_POSITIONS) if position is not None and math.isclose(position, t)), None)
    else:
        tick = on_tick(value, e['vmin'], e['vmax']) if value is not None else None
    return dict(id=e['id'], point_id=e['point_id'], source_group=e['source_group'], condition=e['condition'],
                reference=e['reference'], reference_position=e['reference_position'], predicted_value=value,
                predicted_position=position, stated_position=stated, valid=position is not None,
                tick=tick, nearest_tick=min(range(5), key=lambda i: abs(TICK_POSITIONS[i] - e['reference_position'])),
                raw_response=raw, status=r.get('status', 'missing'))


def summarize(rows, key):
    """Per-group Spearman and MAE for positions in `key`, plus whether the condition tracks the target."""
    groups = {}
    for g in sorted({r['source_group'] for r in rows}):
        gs = [r for r in rows if r['source_group'] == g and r[key] is not None]
        groups[g] = dict(n=sum(r['source_group'] == g for r in rows), valid=len(gs),
                         spearman=spearman([r['reference_position'] for r in gs], [r[key] for r in gs]),
                         position_mae=statistics.mean(abs(r[key] - r['reference_position']) for r in gs) if gs else None,
                         midpoint_constant_mae=statistics.mean(abs(.5 - r['reference_position']) for r in gs) if gs else None)
    valid = [r for r in rows if r[key] is not None]
    maes = [g['position_mae'] for g in groups.values() if g['position_mae'] is not None]
    consts = [g['midpoint_constant_mae'] for g in groups.values() if g['midpoint_constant_mae'] is not None]
    tracks = (all(g['spearman'] is not None and g['spearman'] >= .5 for g in groups.values())
              and len(maes) == len(groups) > 0 and statistics.mean(maes) < statistics.mean(consts))
    return dict(n=len(rows), valid=len(valid), groups=groups,
                source_equal_position_mae=statistics.mean(maes) if maes else None,
                source_equal_midpoint_constant_mae=statistics.mean(consts) if consts else None,
                tracks_target=tracks)


def evaluate(dataset, out):
    m = json.loads((dataset / 'manifest.json').read_text())
    meta = json.loads((out / 'run.json').read_text())
    assert meta['manifest_sha256'] == sha(dataset / 'manifest.json')
    raw = [json.loads(line) for line in (out / 'responses.jsonl').read_text().splitlines() if line.strip()]
    byid = {r['id']: r for r in raw}
    assert len(byid) == len(raw) and set(byid) <= {e['id'] for e in m['entries']}
    rows = [score(e, byid.get(e['id'], {})) for e in m['entries']]
    table(out / 'answers.csv', rows)
    summary = {}
    for condition in CONDITIONS:
        rs = [r for r in rows if r['condition'] == condition]
        s = summarize(rs, 'predicted_position')
        ticked = [r for r in rs if r['tick'] is not None]
        model_rate = [sum(r['tick'] == j for r in ticked) for j in range(5)]
        true_rate = [sum(r['nearest_tick'] == i for r in ticked) for i in range(5)]
        s.update(on_tick=len(ticked), picked_nearest_tick=sum(r['tick'] == r['nearest_tick'] for r in ticked),
                 expected_if_independent_of_truth=(sum(a * b for a, b in zip(true_rate, model_rate)) / len(ticked)) if ticked else None,
                 tick_choices=model_rate)
        if condition.endswith('steps'):
            s['stated_position'] = summarize(rs, 'stated_position')
        summary[condition] = s
    dump(out / 'summary.json', summary)
    for c, s in summary.items():
        mae = s['source_equal_position_mae']
        print(f"{c:16s} valid {s['valid']}/{s['n']}  spearman {[None if g['spearman'] is None else round(g['spearman'], 2) for g in s['groups'].values()]}"
              f"  posMAE {'-' if mae is None else round(mae, 3)} vs 0.5-const {s['source_equal_midpoint_constant_mae']:.3f}"
              f"  on-tick {s['on_tick']}  tracks={s['tracks_target']}")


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
