#!/usr/bin/env python3
"""Frozen held-out run: colorbar position at a marked point, on the 380 v1 test points.

Protocol: docs/continuous-value-heldout-protocol.md. Map inputs are the existing v1 images (unchanged hashes);
only the patch control is newly rendered. Prompts and scoring are the dev2 ones.
"""
import argparse
import json
from pathlib import Path

from color_matching import ROOT, MODEL, REVISION, sha, dump, table
from continuous_value import SETTINGS
from continuous_value_diagnostic import MAP_TARGET, PATCH_TARGET, PATCH_BOX, BASE_GENERATION, position_prompt, score
import continuous_value_dev2 as dev2

V1 = ROOT / 'experiments/continuous-value-v1'
DATASET = ROOT / 'experiments/continuous-value-heldout'
PROMPTS = {'map_position': position_prompt(MAP_TARGET), 'patch_position': position_prompt(PATCH_TARGET)}
CONDITIONS = ['scale5-position', 'full-position', 'patch-target']
MAP_INPUTS = {'scale5-position': 'scale_5x', 'full-position': 'full_baseline'}
GRAY = (191, 191, 191)
MAX_NEW_TOKENS = 24
SEED = 20261123


def patch(clean, color):
    """dev2 plain-patch layout: map area gray, colorbar untouched, the patch square in `color`."""
    im = clean.copy()
    im.paste(GRAY, (0, 0, 795, 520))
    im.paste(color, PATCH_BOX)
    return im


def prepare(out):
    from PIL import Image
    if out.exists():
        raise ValueError(f'{out} exists; use a new versioned path')
    m = json.loads((V1 / 'manifest.json').read_text())
    clean_paths = {s['source_id']: s['clean_image'] for s in m['sources']}
    by = {(e['point_id'], e['case']): e for e in m['entries'] if e['split'] == 'test'}
    points = sorted({p for p, _ in by})
    assert len(points) == 380
    (out / 'images').mkdir(parents=True)
    entries = []
    for pid in points:
        base = by[(pid, 'scale_5x')]
        color = tuple(base['reference_rgb'])
        with Image.open(V1 / clean_paths[base['source_id']]) as im:
            clean = im.convert('RGB')
        assert clean.getpixel((base['x'], base['y'])) == color
        path = out / 'images' / f'{pid}-patch.png'
        patch(clean, color).save(path)
        images = {c: (V1 / by[(pid, case)]['image'], by[(pid, case)]['image_sha256']) for c, case in MAP_INPUTS.items()}
        images['patch-target'] = (path, sha(path))
        for cond in CONDITIONS:
            image, digest = images[cond]
            assert sha(image) == digest
            entries.append(dict(
                id=f'{pid}-{cond}', point_id=pid, source_group=base['source_group'], source_id=base['source_id'],
                model=MODEL, condition=cond, prompt_kind='position',
                prompt_key='patch_position' if cond == 'patch-target' else 'map_position',
                image=str(image.relative_to(ROOT)), image_sha256=digest, reference=base['reference'],
                reference_position=(base['reference'] - base['vmin']) / (base['vmax'] - base['vmin']),
                vmin=base['vmin'], vmax=base['vmax'], units=base['units'], x=base['x'], y=base['y'],
                reference_rgb=list(color), v1_id=f'{pid}-scale_5x'))
    dump(out / 'manifest.json', dict(
        experiment='continuous-value-heldout', v1_manifest_sha256=sha(V1 / 'manifest.json'), model=MODEL,
        revision=REVISION, settings=SETTINGS['baseline'], prompts=PROMPTS, generation=BASE_GENERATION,
        max_new_tokens=MAX_NEW_TOKENS, seed=SEED, entries=entries))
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


def by_fifth(rows):
    import numpy as np
    out = []
    for k in range(5):
        rs = [r for r in rows if min(int(r['reference_position'] * 5), 4) == k]
        ans = [r['predicted_position'] for r in rs if r['predicted_position'] is not None]
        out.append(dict(n=len(rs), median_answer=float(np.median(ans)) if ans else None))
    return out


def paired_vs_v1(rows, v1_answers, rng):
    """Group-equal paired change in position MAE vs v1 scale_5x (value prompt) on the same points."""
    import csv
    import numpy as np
    base = {}
    for r in csv.DictReader(open(v1_answers)):
        if r['case'] == 'scale_5x':
            base[r['id']] = None if r['valid'] != 'True' else float(r['prediction'])
    err = lambda pred, t: 1. if pred is None else abs(pred - t)
    groups = sorted({r['source_group'] for r in rows})
    diff = []
    for g in groups:
        d = []
        for r in (r for r in rows if r['source_group'] == g):
            v = base[r['v1_id']]
            v1_pos = None if v is None else (v - r['vmin']) / (r['vmax'] - r['vmin'])
            d.append(err(r['predicted_position'], r['reference_position']) - err(v1_pos, r['reference_position']))
        diff.append(np.mean(d))
    diff = np.array(diff)
    idx = rng.integers(0, len(groups), (dev2.BOOT, len(groups)))
    return dict(paired_mae_change=float(diff.mean()),
                paired_mae_change_ci=[float(np.percentile(diff[idx].mean(1), q)) for q in (2.5, 97.5)])


def evaluate(dataset, out, v1_answers=None):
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
        row.update(model=e['model'], v1_id=e['v1_id'], vmin=e['vmin'], vmax=e['vmax'])
        rows.append(row)
    table(out / 'answers.csv', rows)
    rng = np.random.default_rng(SEED)
    summary = {}
    for c in CONDITIONS:
        rs = [r for r in rows if r['condition'] == c]
        summary[c] = dev2.summarize(rs, rng)
        summary[c]['by_fifth'] = by_fifth(rs)
    if v1_answers is not None:
        summary['scale5-position']['vs_v1_scale_5x_value'] = paired_vs_v1(
            [r for r in rows if r['condition'] == 'scale5-position'], v1_answers, rng)
    dump(out / ('summary.json' if v1_answers is None else 'summary_vs_v1.json'), summary)
    for c, s in summary.items():
        x = s.get('vs_v1_scale_5x_value')
        print(f"{c:16s} valid {s['valid']}/{s['n']}  median rho {s['median_group_spearman']:.2f}  "
              f"MAE {s['position_mae']:.3f} vs best-const {s['best_constant_mae']:.3f}  tracks={s['tracks_target']}  "
              f"by fifth {[(f['n'], f['median_answer']) for f in s['by_fifth']]}"
              + (f"  dMAE vs v1 {x['paired_mae_change']:+.3f} {[round(v, 3) for v in x['paired_mae_change_ci']]}"
                 if x else ''))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'run', 'evaluate'])
    p.add_argument('--dataset', type=Path, default=DATASET)
    p.add_argument('--output', type=Path)
    p.add_argument('--v1-answers', type=Path, help='v1 answers.csv for the paired comparison (evaluate only)')
    args = p.parse_args()
    if args.mode == 'prepare':
        prepare(args.dataset)
    elif args.output is None:
        p.error('--output required')
    elif args.mode == 'run':
        run(args.dataset, args.output)
    else:
        evaluate(args.dataset, args.output, args.v1_answers)
