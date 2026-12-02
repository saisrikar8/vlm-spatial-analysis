#!/usr/bin/env python3
"""Isolation test on the dev2 points: rings x target size x map x prompt wording.

Protocol: docs/continuous-value-isolation-protocol.md. Built from the filled-marker manifest (target pixel and
color per point), like the context run. Reused images are regenerated and checked pixel-identical to the
earlier runs' files. Development only.
"""
import argparse
import csv
import json
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import SETTINGS
from continuous_value_diagnostic import MAP_TARGET, PATCH_TARGET, BASE_GENERATION, position_prompt, score
import continuous_value_dev2 as dev2
import continuous_value_filled as filled
import continuous_value_context as ctx
from continuous_value_sweep import r2

FILLED = ROOT / 'experiments/continuous-value-filled'
DEV2 = ROOT / 'experiments/continuous-value-dev2'
CONTEXT = ROOT / 'experiments/continuous-value-context'
DATASET = ROOT / 'experiments/continuous-value-isolation'
MIDDLE_TARGET = 'the color at the exact middle of the area above the colorbar'
PROMPTS = {'middle': position_prompt(MIDDLE_TARGET), 'center': position_prompt(MAP_TARGET),
           'patch': position_prompt(PATCH_TARGET)}
IMAGES = ['square', 'square-rings', 'disk', 'disk-rings', 'crop-rings', 'crop']
# condition -> earlier run's id suffix (None = new)
CONDITIONS = {f'{i}@middle': None for i in IMAGES}
CONDITIONS.update({'square@patch': ('context', 'patch-target'), 'square-rings@patch': None,
                   'square-rings@center': ('context', 'scale5-uniform'),
                   'disk-rings@center': ('context', 'scale5-isolated'),
                   'crop-rings@center': ('dev2', 'scale5-position')})
PAIRS = [('square@middle', 'square-rings@middle', 'rings on a large square'),
         ('square@patch', 'square-rings@patch', 'rings on a large square (patch prompt)'),
         ('square@middle', 'disk@middle', 'size of the colored area'),
         ('disk@middle', 'disk-rings@middle', 'rings on a small disk'),
         ('disk-rings@middle', 'crop-rings@middle', 'real map around the marker'),
         ('crop@middle', 'crop-rings@middle', 'rings on the real crop'),
         ('square-rings@patch', 'square-rings@center', 'prompt: patch -> center (square with rings)'),
         ('square-rings@middle', 'square-rings@center', 'prompt: middle -> center (square with rings)'),
         ('square@patch', 'square@middle', 'prompt: patch -> middle (plain square)'),
         ('crop-rings@center', 'crop-rings@middle', 'prompt: center -> middle (real crop)')]
SEED = 20261130


def disk(clean, px, py, color):
    """The filled disk on gray without rings, then the dev2 5x crop."""
    from PIL import ImageDraw
    full = ctx.blank(clean)
    r = filled.FILL_RADIUS
    ImageDraw.Draw(full).ellipse((px - r, py - r, px + r, py + r), fill=color)
    return filled.scale5(full, px, py)


def images_for(clean, px, py, color):
    marked = clean.copy()
    ctx.rings(marked, px, py)
    return {'square': ctx.patch(clean, color), 'square-rings': ctx.uniform(clean, px, py, color),
            'disk': disk(clean, px, py, color), 'disk-rings': ctx.isolated(clean, px, py, color),
            'crop-rings': filled.scale5(marked, px, py), 'crop': filled.scale5(clean, px, py)}


def same_pixels(a, path):
    from PIL import Image
    with Image.open(path) as im:
        return a.tobytes() == im.convert('RGB').tobytes()


def prepare(out):
    from PIL import Image
    m = json.loads((FILLED / 'manifest.json').read_text())
    (out / 'images').mkdir(parents=True)
    entries = []
    for e in [e for e in m['entries'] if e['condition'] == 'scale5-filled-center']:
        px, py = e['center_xy']
        color = tuple(e['fill_rgb'])
        pid = e['point_id']
        with Image.open(DEV2 / 'images' / f"{e['map_id']}-clean.png") as im:
            clean = im.convert('RGB')
        assert clean.getpixel((px, py)) == color
        ims = images_for(clean, px, py, color)
        assert same_pixels(ims['square'], CONTEXT / 'images' / f'{pid}-patch-target.png')
        assert same_pixels(ims['square-rings'], CONTEXT / 'images' / f'{pid}-scale5-uniform.png')
        assert same_pixels(ims['disk-rings'], CONTEXT / 'images' / f'{pid}-scale5-isolated.png')
        assert same_pixels(ims['crop-rings'], DEV2 / 'images' / f'{pid}-scale5.png')
        paths = {}
        for name, im in ims.items():
            assert im.getpixel((397, 252)) == color and im.getpixel((100, 600)) == clean.getpixel((100, 600))
            paths[name] = out / 'images' / f'{pid}-{name}.png'
            im.save(paths[name])
        for cond, earlier in CONDITIONS.items():
            image, prompt = cond.split('@')
            path = paths[image]
            entries.append(dict(
                id=f'{pid}-{cond}', point_id=pid, map_id=e['map_id'], source_group=e['source_group'],
                model=e['model'], condition=cond, image_kind=image, prompt_kind='position', prompt_key=prompt,
                image=str(path.relative_to(ROOT)), image_sha256=sha(path), reference=e['reference'],
                reference_position=e['reference_position'], vmin=e['vmin'], vmax=e['vmax'], units=e['units'],
                center_xy=[px, py], fill_rgb=list(color),
                earlier_id=None if earlier is None else f'{pid}-{earlier[1]}'))
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-isolation', filled_manifest_sha256=sha(FILLED / 'manifest.json'),
        model=MODEL, revision=REVISION, settings=SETTINGS['baseline'], prompts=PROMPTS,
        generation=BASE_GENERATION, max_new_tokens=filled.MAX_NEW_TOKENS, seed=SEED,
        fill_radius=filled.FILL_RADIUS, conditions=list(CONDITIONS), entries=entries))
    table(out / 'answer_key.csv', entries)
    print(f'{len(entries)} calls, {len(entries) // len(CONDITIONS) * len(IMAGES)} images -> {out}')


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


def err(r):
    return abs(r['predicted_position'] - r['reference_position']) if r['predicted_position'] is not None else 1.


def paired(a, b, rng):
    """Group-weighted mean of err(b) - err(a) on the same points, with a group bootstrap interval."""
    import numpy as np
    bp = {r['point_id']: r for r in b}
    groups = sorted({r['source_group'] for r in a})
    diff = np.array([np.mean([err(bp[r['point_id']]) - err(r) for r in a if r['source_group'] == g])
                     for g in groups])
    idx = rng.integers(0, len(groups), (dev2.BOOT, len(groups)))
    return dict(mae_change=float(diff.mean()),
                mae_change_ci=[float(np.percentile(diff[idx].mean(1), q)) for q in (2.5, 97.5)])


def by_fifth(rows):
    import numpy as np
    v = [[r['predicted_position'] for r in rows if filled.fifth(r['reference_position']) == k
          and r['predicted_position'] is not None] for k in range(5)]
    return [float(np.median(x)) if x else None for x in v]


def earlier_answers(paths):
    """id -> raw_response from earlier answers.csv files."""
    out = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            out[r['id']] = r['raw_response']
    return out


def evaluate(dataset, out, earlier=()):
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
        row.update(point_id=e['point_id'], map_id=e['map_id'], image_kind=e['image_kind'],
                   prompt_key=e['prompt_key'], earlier_id=e['earlier_id'])
        rows.append(row)
    table(out / 'answers.csv', rows)
    rng = np.random.default_rng(SEED)
    cond = {c: [r for r in rows if r['condition'] == c] for c in CONDITIONS}
    summary = {'conditions': {}, 'pairs': []}
    for c, rs in cond.items():
        s = dev2.summarize(rs, rng)
        s.pop('groups')
        s.update(r2(rs), median_answer_by_fifth=by_fifth(rs))
        summary['conditions'][c] = s
    for a, b, label in PAIRS:
        summary['pairs'].append(dict(a=a, b=b, isolates=label, **paired(cond[a], cond[b], rng)))
    if earlier:
        old = earlier_answers(earlier)
        summary['repeats'] = {}
        for c, rs in cond.items():
            if CONDITIONS[c] is None:
                continue
            same = sum(old[r['earlier_id']].strip() == r['raw_response'].strip() for r in rs)
            summary['repeats'][c] = dict(same_answer=same, n=len(rs))
    dump(out / ('summary.json' if not earlier else 'summary_with_repeats.json'), summary)
    for c, s in summary['conditions'].items():
        print(f"{c:22s} MAE {s['position_mae']:.3f} [{s['position_mae_ci'][0]:.3f}, {s['position_mae_ci'][1]:.3f}]"
              f"  rho {s['median_group_spearman']:+.2f}  R² {s['r2_identity']:+.2f}  by fifth "
              f"{[round(v, 2) for v in s['median_answer_by_fifth']]}  valid {s['valid']}/{s['n']}")
    for p in summary['pairs']:
        print(f"{p['isolates']:45s} dMAE {p['mae_change']:+.3f} [{p['mae_change_ci'][0]:+.3f}, {p['mae_change_ci'][1]:+.3f}]")
    for c, x in summary.get('repeats', {}).items():
        print(f"repeat {c:22s} same answer {x['same_answer']}/{x['n']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--output', type=Path)
    p.add_argument('--earlier', type=Path, nargs='*', default=(),
                   help='earlier answers.csv files (context, dev2) for the repeat check (evaluate only)')
    args = p.parse_args()
    if args.mode == 'prepare':
        prepare(args.dataset)
    elif args.output is None:
        p.error('--output required')
    elif args.mode == 'run':
        run(args.dataset, args.output)
    else:
        evaluate(args.dataset, args.output, args.earlier)
