#!/usr/bin/env python3
"""Inference-only full/crop/two-view comparison with duplicate-image control."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import statistics
from color_matching import ROOT,MODEL,REVISION,sha,dump,table

CONDITIONS=('full','crop','global_local','full_twice')
PROMPT=('All supplied images depict the same marked map point and the same six numbered color choices. '
        'Which numbered swatch best matches the underlying map color at the CENTER of the circular marker? '
        'Use the available views together. Match the map color, not the marker outline or grid lines. '
        'Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.')
GENERATION=dict(do_sample=False,num_beams=1,repetition_penalty=1.,max_new_tokens=16,use_cache=True)


def prepare(source,trained,out):
    if out.exists():raise ValueError('Choose new dataset')
    m=json.loads((source/'manifest.json').read_text());groups={}
    for e in m['entries']:
        if e['split'] in ['dev','test']:groups.setdefault(e['point_id'],{})[e['condition']]=e
    dev={}
    for pid,g in groups.items():
        if g['full']['split']=='dev':dev.setdefault(g['full']['source_group'],pid)
    selected=list(dev.values())+[pid for pid,g in groups.items() if g['full']['split']=='test']
    assert len(selected)==50
    metadata=trained/'full-joint/run.json';t=json.loads(metadata.read_text())
    if t['status']!='finished' or t['adapter_site']!='joint' or t['dataset_sha256']!=sha(source/'manifest.json'):raise ValueError('Adapter identity mismatch')
    out.mkdir(parents=True);(out/'images').mkdir();entries=[]
    for i,pid in enumerate(selected):
        g=groups[pid];paths={}
        for c in ['full','crop']:
            e=g[c];p=source/e['image']
            if sha(p)!=e['image_sha256']:raise ValueError('Image changed')
            paths[c]=f'images/{pid}-{c}.png';shutil.copyfile(p,out/paths[c])
        combos=dict(full=[paths['full']],crop=[paths['crop']],global_local=[paths['full'],paths['crop']],full_twice=[paths['full'],paths['full']])
        e=g['full'];order=CONDITIONS[i%4:]+CONDITIONS[:i%4]
        for condition in order:
            images=combos[condition];entries.append(dict(id=pid+'-'+condition,point_id=pid,condition=condition,split='development' if e['split']=='dev' else 'test',source_group=e['source_group'],answer=e['answer'],images=images,image_sha256=[sha(out/p) for p in images]))
    dump(out/'manifest.json',dict(experiment='global_local_v1',model=MODEL,revision=REVISION,prompt=PROMPT,generation=GENERATION,
        settings=dict(min_pixels=3136,max_pixels=1003520),training_metadata_sha256=sha(metadata),adapter_sha256=t['adapter_sha256'],
        source_manifest_sha256=sha(source/'manifest.json'),examples=entries))
    table(out/'answer_key.csv',entries);print('Prepared 200 calls: 48 test points and 2 dev controls × 4 conditions.')


def evaluate(dataset,out):
    m=json.loads((dataset/'manifest.json').read_text());meta=json.loads((out/'run.json').read_text())
    if meta['manifest_sha256']!=sha(dataset/'manifest.json'):raise ValueError('Manifest mismatch')
    raw=[json.loads(x) for x in (out/'responses.jsonl').read_text().splitlines()];byid={r['id']:r for r in raw}
    if len(byid)!=len(raw) or set(byid)-{e['id'] for e in m['examples']}:raise ValueError('Unknown/duplicate response')
    rows=[]
    for e in m['examples']:
        r=byid.get(e['id'],{});p=r.get('raw_response','').strip();valid=r.get('status')=='ok' and re.fullmatch('[1-6]',p) is not None
        rows.append(dict(id=e['id'],point_id=e['point_id'],split=e['split'],source_group=e['source_group'],condition=e['condition'],reference=e['answer'],prediction=p,valid=valid,correct=valid and p==e['answer'],status=r.get('status','missing'),visual_tokens=r.get('visual_tokens'),generation_seconds=r.get('generation_seconds'),peak_allocated_bytes=r.get('peak_allocated_bytes'),raw_response=r.get('raw_response','')))
    table(out/'answers.csv',rows);summary={}
    for split in ['development','test']:
        summary[split]={}
        for c in CONDITIONS:
            rs=[r for r in rows if r['split']==split and r['condition']==c];ok=[r for r in rs if r['status']=='ok']
            d=dict(n=len(rs),correct=sum(r['correct'] for r in rs),valid=sum(r['valid'] for r in rs),accuracy=statistics.mean(r['correct'] for r in rs),oom=sum(r['status']=='oom' for r in rs))
            for k in ['visual_tokens','generation_seconds','peak_allocated_bytes']:d['mean_'+k]=statistics.mean(r[k] for r in ok) if ok else None
            d['per_source']={g:dict(n=len(gs:=[r for r in rs if r['source_group']==g]),correct=sum(r['correct'] for r in gs)) for g in sorted({r['source_group'] for r in rs})}
            summary[split][c]=d
    pairs=[]
    for pid in dict.fromkeys(e['point_id'] for e in m['examples']):
        g={r['condition']:r for r in rows if r['point_id']==pid};row=dict(point_id=pid,split=g['full']['split'])
        for c in CONDITIONS:row[c+'_prediction']=g[c]['prediction'];row[c+'_correct']=g[c]['correct']
        pairs.append(row)
    table(out/'paired_answers.csv',pairs);summary['notes']=['Fixed saved joint adapter, no training; all views and choices refer to the same point.',
        'Same new prompt for all conditions; rerun single-view controls rather than relying on old prompt scores.',
        'Two-view input has more tokens than one view. Full-twice is a matching two-image/token-budget control.',
        'Reused exploratory points; not fresh confirmation, numerical map reading or a novel architecture.']
    dump(out/'summary.json',summary);print(json.dumps(summary))


def run(dataset,adapter_root,out):
    import os,time,torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,set_seed
    from peft import PeftModel
    if out.exists():raise ValueError('Choose new output')
    m=json.loads((dataset/'manifest.json').read_text())
    if m['prompt']!=PROMPT or m['generation']!=GENERATION or m['revision']!=REVISION:raise ValueError('Protocol changed')
    if sha(adapter_root/'run.json')!=m['training_metadata_sha256']:raise ValueError('Adapter source mismatch')
    for name,digest in m['adapter_sha256'].items():
        if sha(adapter_root/'adapter'/name)!=digest:raise ValueError('Adapter changed')
    for e in m['examples']:
        for p,d in zip(e['images'],e['image_sha256']):
            if sha(dataset/p)!=d:raise ValueError('Image changed')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported();set_seed(20261108);out.mkdir(parents=True)
    meta=dict(status='loading',manifest_sha256=sha(dataset/'manifest.json'),script_sha256=sha(__file__),model=MODEL,revision=REVISION,prompt=PROMPT,generation=GENERATION,
        adapter_sha256=m['adapter_sha256'],gpu=torch.cuda.get_device_name(0),job_id=os.getenv('SLURM_JOB_ID'),packages={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','pillow','accelerate']})
    dump(out/'run.json',meta)
    processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION,**m['settings'])
    base=Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa')
    model=PeftModel.from_pretrained(base,str(adapter_root/'adapter'),is_trainable=False).eval()
    for p in model.parameters():p.requires_grad_(False)
    meta['status']='running';dump(out/'run.json',meta)
    with (out/'responses.jsonl').open('x') as stream:
        for e in m['examples']:
            images=[]
            for p in e['images']:
                with Image.open(dataset/p) as im:images.append(im.convert('RGB'))
            content=[dict(type='image') for _ in images]+[dict(type='text',text=PROMPT)]
            text=processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=images,return_tensors='pt');grid=inputs['image_grid_thw'].tolist();merge=processor.image_processor.merge_size
            count=sum(t*h*w//merge**2 for t,h,w in grid);actual=int((inputs.input_ids==processor.tokenizer.convert_tokens_to_ids(processor.image_token)).sum())
            if actual!=count:raise ValueError('Token accounting mismatch')
            record=dict(id=e['id'],condition=e['condition'],visual_tokens=count,image_grid_thw=grid);generated=None
            try:
                inputs=inputs.to(model.device);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
                with torch.inference_mode():generated=model.generate(**inputs,**GENERATION)
                torch.cuda.synchronize();record.update(status='ok',raw_response=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0],generation_seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
            except torch.cuda.OutOfMemoryError as error:record.update(status='oom',raw_response='',error=str(error),generation_seconds=None,peak_allocated_bytes=torch.cuda.max_memory_allocated())
            finally:del inputs,generated;torch.cuda.empty_cache()
            stream.write(json.dumps(record)+'\n');stream.flush();print(e['id'],record['status'],record.get('raw_response'),flush=True)
    meta['status']='finished';dump(out/'run.json',meta);evaluate(dataset,out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','evaluate']);p.add_argument('--dataset',type=Path,default=ROOT/'experiments/global-local-v1');p.add_argument('--source',type=Path,default=ROOT/'experiments/color-sft-v1');p.add_argument('--trained',type=Path,default=ROOT/'analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688');p.add_argument('--adapter-root',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.mode=='prepare':prepare(a.source,a.trained,a.dataset)
    elif a.output is None:p.error('--output required')
    elif a.mode=='evaluate':evaluate(a.dataset,a.output)
    elif a.adapter_root is None:p.error('--adapter-root required')
    else:run(a.dataset,a.adapter_root,a.output)
