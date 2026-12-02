#!/usr/bin/env python3
"""Inference-only base/language/joint × processor-resolution comparison."""
from contextlib import nullcontext
import argparse
import json
from pathlib import Path
import shutil
from color_matching import ROOT,MODEL,REVISION,sha,dump,table
from plain_patch_matching import PROMPT
from resolution_color_matching import SETTINGS,input_record,evaluate

BACKENDS=('base','language','joint')
GENERATION=dict(do_sample=False,num_beams=1,repetition_penalty=1.,max_new_tokens=16,use_cache=True)


def prepare(source,trained,out):
    if out.exists():raise ValueError('Choose a new dataset path')
    m=json.loads((source/'manifest.json').read_text())
    test=[e for e in m['entries'] if e['split']=='test' and e['condition']=='full'];dev={}
    for e in m['entries']:
        if e['split']=='dev' and e['condition']=='full':dev.setdefault(e['source_group'],e)
    if len(test)!=48 or len(dev)!=2:raise ValueError('Unexpected held-out scope')
    chosen=list(dev.values())+test
    identities={}
    for site in ['language','joint']:
        meta=json.loads((trained/f'full-{site}'/'run.json').read_text())
        if meta['status']!='finished' or meta['adapter_site']!=site or meta['dataset_sha256']!=sha(source/'manifest.json'):raise ValueError('Adapter training identity mismatch')
        identities[site]=dict(adapter_sha256=meta['adapter_sha256'],training_metadata_sha256=sha(trained/f'full-{site}'/'run.json'))
    out.mkdir(parents=True);(out/'images').mkdir();entries=[]
    for index,e in enumerate(chosen):
        if sha(source/e['image'])!=e['image_sha256']:raise ValueError('Image changed')
        image=f"images/{e['point_id']}.png";shutil.copyfile(source/e['image'],out/image)
        for setting in (['baseline','high'] if index%2==0 else ['high','baseline']):
            entries.append(dict(id=e['point_id']+'-'+setting,point_id=e['point_id'],condition=setting,split='development' if e['split']=='dev' else 'test',
                map_id=e['map_id'],source_group=e['source_group'],answer=e['answer'],image=image,image_sha256=sha(out/image)))
    dump(out/'manifest.json',dict(experiment='trained_resolution_comparison_v1',model=MODEL,revision=REVISION,prompt=PROMPT,settings=SETTINGS,generation=GENERATION,
        training_dataset_sha256=sha(source/'manifest.json'),adapters=identities,backends=list(BACKENDS),seed=20261108,
        scope='48 previously inspected test full maps, plus two development controls. No training. Six inference conditions; exploratory.',examples=entries))
    table(out/'answer_key.csv',entries);print('Prepared 48 test images + two development controls, 300 inference calls.')


def summarize(dataset,out):
    m=json.loads((dataset/'manifest.json').read_text());rows=[];results={}
    for backend in BACKENDS:
        p=out/backend;meta=json.loads((p/'run.json').read_text())
        if meta['status']!='finished' or meta['manifest_sha256']!=sha(dataset/'manifest.json'):raise ValueError('Incomplete/mixed inference run')
        evaluate(dataset,p);s=json.loads((p/'summary.json').read_text());results[backend]=s
        for condition in SETTINGS:
            d=s['test']['conditions'][condition]
            rows.append(dict(backend=backend,resolution=condition,n=s['test']['n'],correct=d['correct'],valid=d['valid'],accuracy=d['accuracy'],
                mean_visual_tokens=d['mean_visual_tokens'],generation_seconds=d['mean_generation_seconds'],peak_allocated_bytes=d['mean_peak_allocated_bytes']))
    table(out/'comparison.csv',rows);dump(out/'comparison.json',dict(results=results,notes=['No training; existing saved adapters unchanged.',
        'All 48 test images already inspected in model-development comparisons. Exploratory, not fresh confirmation.',
        'Same input files/prompt/generation at both resolutions. High resolution upsamples existing source pixels.']))
    print(json.dumps(rows))


def run(dataset,adapters,out):
    import importlib.metadata,os,sys,time
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,set_seed
    from peft import PeftModel
    if out.exists():raise ValueError('Choose a new output path')
    m=json.loads((dataset/'manifest.json').read_text())
    if m['experiment']!='trained_resolution_comparison_v1' or m['settings']!=SETTINGS or m['prompt']!=PROMPT or m['generation']!=GENERATION or m['revision']!=REVISION:raise ValueError('Protocol changed')
    if importlib.metadata.version('peft')!='0.17.1':raise ValueError('Unexpected PEFT')
    for e in m['examples']:
        if sha(dataset/e['image'])!=e['image_sha256']:raise ValueError('Image changed')
    for site in ['language','joint']:
        p=adapters/f'full-{site}'
        if sha(p/'run.json')!=m['adapters'][site]['training_metadata_sha256']:raise ValueError('Training metadata changed')
        for name,digest in m['adapters'][site]['adapter_sha256'].items():
            if sha(p/'adapter'/name)!=digest:raise ValueError('Adapter changed')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported();set_seed(m['seed']);out.mkdir(parents=True)
    processors={c:AutoProcessor.from_pretrained(MODEL,revision=REVISION,**opts) for c,opts in SETTINGS.items()}
    inspection=[]
    for e in m['examples']:
        with Image.open(dataset/e['image']) as im:image=im.convert('RGB')
        inputs,info=input_record(processors[e['condition']],image,PROMPT);del inputs
        inspection.append(dict(id=e['id'],point_id=e['point_id'],condition=e['condition'],**info))
    for pid in {e['point_id'] for e in inspection}:
        g={e['condition']:e for e in inspection if e['point_id']==pid}
        if g['high']['visual_tokens']<3*g['baseline']['visual_tokens']:raise ValueError('Resolution manipulation failed')
    dump(out/'processor_inspection.json',inspection)
    base=Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa').eval()
    model=PeftModel.from_pretrained(base,str(adapters/'full-language/adapter'),adapter_name='language',is_trainable=False)
    model.load_adapter(str(adapters/'full-joint/adapter'),adapter_name='joint',is_trainable=False)
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.eval()
    for backend in BACKENDS:
        folder=out/backend;folder.mkdir()
        meta=dict(status='running',backend=backend,manifest_sha256=sha(dataset/'manifest.json'),script_sha256=sha(__file__),model=MODEL,revision=REVISION,
            code_sha256={name:sha(Path(__file__).with_name(name)) for name in ['trained_resolution_comparison.py','resolution_color_matching.py','plain_patch_matching.py','color_matching.py']},
            processors={c:dict(processor_class=type(p.image_processor).__name__,config=p.image_processor.to_dict()) for c,p in processors.items()},
            prompt=PROMPT,settings=SETTINGS,generation=GENERATION,adapters=m['adapters'],gpu=torch.cuda.get_device_name(0),python=sys.version,job_id=os.getenv('SLURM_JOB_ID'),
            packages={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','pillow','accelerate']})
        dump(folder/'run.json',meta)
        if backend!='base':model.set_adapter(backend)
        for parameter in model.parameters():parameter.requires_grad_(False)
        with (model.disable_adapter() if backend=='base' else nullcontext()):
            with (folder/'responses.jsonl').open('x') as stream:
                for e in m['examples']:
                    inputs=generated=None
                    with Image.open(dataset/e['image']) as im:image=im.convert('RGB')
                    start=time.perf_counter();inputs,info=input_record(processors[e['condition']],image,PROMPT)
                    record=dict(id=e['id'],condition=e['condition'],**info,preprocess_seconds=time.perf_counter()-start)
                    try:
                        inputs=inputs.to(model.device);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                        with torch.inference_mode():generated=model.generate(**inputs,**GENERATION)
                        torch.cuda.synchronize();record.update(status='ok',generation_seconds=time.perf_counter()-start,raw_response=processors[e['condition']].batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0],
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                    except torch.cuda.OutOfMemoryError as error:
                        record.update(status='oom',raw_response='',error=str(error),generation_seconds=None,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                    finally:del inputs,generated;torch.cuda.empty_cache()
                    stream.write(json.dumps(record)+'\n');stream.flush();print(backend,e['id'],record['status'],record.get('raw_response'),flush=True)
        meta['status']='finished';dump(folder/'run.json',meta);evaluate(dataset,folder)
    summarize(dataset,out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','evaluate']);p.add_argument('--dataset',type=Path,default=ROOT/'experiments/trained-resolution-v1');p.add_argument('--source',type=Path,default=ROOT/'experiments/color-sft-v1');p.add_argument('--adapters-root',type=Path,default=ROOT/'analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.mode=='prepare':prepare(a.source,a.adapters_root,a.dataset)
    elif a.output is None:p.error('--output required')
    elif a.mode=='run':run(a.dataset,a.adapters_root,a.output)
    else:summarize(a.dataset,a.output)
