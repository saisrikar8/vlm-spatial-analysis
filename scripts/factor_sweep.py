#!/usr/bin/env python3
"""Controlled context/target-scale/processor-resolution diagnostic, base model only."""
import argparse,json,re,statistics
from pathlib import Path
from color_matching import ROOT,MODEL,REVISION,sha,dump,table
from plain_patch_matching import PROMPT
from grid_localization import PROMPT as LOCATION_PROMPT
from resolution_color_matching import input_record
SETTINGS={'low':dict(min_pixels=125440,max_pixels=125440),'baseline':dict(min_pixels=3136,max_pixels=1003520),'high':dict(min_pixels=2007040,max_pixels=2007040)}
CASES={'full_low':('full','low'),'full_baseline':('full','baseline'),'full_high':('full','high'),'masked':('masked','baseline'),'small_centered':('small_centered','baseline'),'large_centered':('large_centered','baseline')}
CASES.update({'size_3x':('size_3x','baseline'),'size_4x':('size_4x','baseline'),'context_129':('context_129','baseline'),'context_257':('context_257','baseline'),'location_low':('full','low'),'location_baseline':('full','baseline'),'location_high':('full','high')})
GENERATION=dict(do_sample=False,num_beams=1,repetition_penalty=1.,max_new_tokens=16,use_cache=True)


def prepare(out):
 from PIL import Image
 if out.exists():raise ValueError('Choose new output')
 source=ROOT/'experiments/color-sft-v1';m=json.loads((source/'manifest.json').read_text());points={e['point_id']:e for e in m['entries'] if e['condition']=='full'}
 selection=json.loads((ROOT/'experiments/trained-resolution-v1/manifest.json').read_text());ids=list(dict.fromkeys(e['point_id'] for e in selection['examples']))
 out.mkdir(parents=True);(out/'images').mkdir();entries=[]
 for index,pid in enumerate(ids):
  e=points[pid];assert sha(source/e['image'])==e['image_sha256']
  full=Image.open(source/e['image']).convert('RGB');x,y=e['x']+45,e['y']+45;box=(x-32,y-32,x+33,y+33);region=full.crop(box)
  variants={'full':full}
  for name in ['masked','small_centered','large_centered']:
   im=full.copy();im.paste((191,191,191),(0,0,795,520))
   if name=='masked':im.paste(region,(x-32,y-32));assert im.crop(box).tobytes()==region.tobytes()
   elif name=='small_centered':im.paste(region,(365,220));assert im.getpixel((397,252))==tuple(e['reference_rgb'])
   else:im.paste(region.resize((325,325),Image.Resampling.NEAREST),(235,90));assert im.getpixel((397,252))==tuple(e['reference_rgb'])
   assert im.crop((0,520,795,625)).tobytes()==full.crop((0,520,795,625)).tobytes();variants[name]=im
  for scale in [3,4]:
   side=65*scale;left=397-side//2;top=252-side//2;im=full.copy();im.paste((191,191,191),(0,0,795,520));im.paste(region.resize((side,side),Image.Resampling.NEAREST),(left,top));assert im.getpixel((397,252))==tuple(e['reference_rgb']);variants[f'size_{scale}x']=im
  for side in [129,257]:
   left=max(45,x-side//2);top=max(45,y-side//2);right=min(795,x+side//2+1);bottom=min(420,y+side//2+1)
   im=full.copy();im.paste((191,191,191),(0,0,795,520));im.paste(full.crop((left,top,right,bottom)),(left,top));assert im.getpixel((x,y))==tuple(e['reference_rgb']);variants[f'context_{side}']=im
  for im in variants.values():assert im.crop((0,520,795,625)).tobytes()==full.crop((0,520,795,625)).tobytes()
  paths={}
  for name,im in variants.items():paths[name]=f'images/{pid}-{name}.png';im.save(out/paths[name])
  order=list(CASES);order=order[index%len(CASES):]+order[:index%len(CASES)]
  for case in order:
   variant,resolution=CASES[case];p=paths[variant];entries.append(dict(id=pid+'-'+case,point_id=pid,case=case,variant=variant,resolution=resolution,split='development' if e['split']=='dev' else 'test',source_group=e['source_group'],answer=(f"{chr(65+e['x']//125)}{int(e['y']/(375/4))+1}" if case.startswith('location_') else e['answer']),prompt=LOCATION_PROMPT if case.startswith('location_') else PROMPT,image=p,image_sha256=sha(out/p),retained_box=list(box)))
 dump(out/'manifest.json',dict(experiment='factor_sweep_v1',model=MODEL,revision=REVISION,prompt=PROMPT,settings=SETTINGS,cases=CASES,source_manifest_sha256=sha(source/'manifest.json'),entries=entries))
 table(out/'answer_key.csv',entries);print('Prepared',len(entries),'calls; map region and swatch invariants verified.')


def evaluate(dataset,out):
 m=json.loads((dataset/'manifest.json').read_text());meta=json.loads((out/'run.json').read_text());assert meta['manifest_sha256']==sha(dataset/'manifest.json')
 raw=[json.loads(x) for x in (out/'responses.jsonl').read_text().splitlines()];byid={r['id']:r for r in raw}
 if len(raw)!=len(byid) or set(byid)-{e['id'] for e in m['entries']}:raise ValueError('Response membership mismatch')
 rows=[]
 for e in m['entries']:
  r=byid.get(e['id'],{});p=r.get('raw_response','').strip();valid=r.get('status')=='ok' and re.fullmatch('[A-F][1-4]' if e['case'].startswith('location_') else '[1-6]',p) is not None
  rows.append(dict(id=e['id'],point_id=e['point_id'],split=e['split'],source_group=e['source_group'],case=e['case'],reference=e['answer'],prediction=p,valid=valid,correct=valid and p==e['answer'],visual_tokens=r.get('visual_tokens'),generation_seconds=r.get('generation_seconds'),peak_allocated_bytes=r.get('peak_allocated_bytes'),raw_response=r.get('raw_response','')))
 table(out/'answers.csv',rows);summary={}
 for split in ['development','test']:
  summary[split]={}
  for case in CASES:
   rs=[r for r in rows if r['split']==split and r['case']==case];d=dict(n=len(rs),correct=sum(r['correct'] for r in rs),valid=sum(r['valid'] for r in rs),accuracy=statistics.mean(r['correct'] for r in rs))
   for k in ['visual_tokens','generation_seconds','peak_allocated_bytes']:
    values=[r[k] for r in rs if r[k] is not None];d['mean_'+k]=statistics.mean(values) if values else None
   summary[split][case]=d
 dump(out/'summary.json',summary);print(json.dumps(summary))


def run(dataset,out):
 import torch,time,os,importlib.metadata
 from PIL import Image
 from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,set_seed
 if out.exists():raise ValueError('Choose new output')
 m=json.loads((dataset/'manifest.json').read_text());assert m['prompt']==PROMPT and m['settings']==SETTINGS
 for e in m['entries']:assert sha(dataset/e['image'])==e['image_sha256']
 out.mkdir(parents=True);set_seed(20261114)
 meta=dict(status='loading',manifest_sha256=sha(dataset/'manifest.json'),script_sha256=sha(__file__),prompt=PROMPT,model=MODEL,revision=REVISION,settings=SETTINGS,generation=GENERATION,job_id=os.getenv('SLURM_JOB_ID'),packages={p:importlib.metadata.version(p) for p in ['torch','transformers','pillow','accelerate']})
 dump(out/'run.json',meta);processors={k:AutoProcessor.from_pretrained(MODEL,revision=REVISION,**v) for k,v in SETTINGS.items()}
 model=Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa').eval()
 with (out/'responses.jsonl').open('x') as stream:
  for e in m['entries']:
   with Image.open(dataset/e['image']) as im:image=im.convert('RGB')
   processor=processors[e['resolution']];inputs,info=input_record(processor,image,e['prompt']);record=dict(id=e['id'],**info);generated=None
   try:
    inputs=inputs.to(model.device);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.inference_mode():generated=model.generate(**inputs,**GENERATION)
    torch.cuda.synchronize();record.update(status='ok',raw_response=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0],generation_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated())
   except torch.cuda.OutOfMemoryError as error:record.update(status='oom',raw_response='',error=str(error),generation_seconds=None,peak_allocated_bytes=torch.cuda.max_memory_allocated())
   finally:del inputs,generated;torch.cuda.empty_cache()
   stream.write(json.dumps(record)+'\n');stream.flush();print(e['id'],record['status'],flush=True)
 meta['status']='finished';dump(out/'run.json',meta);evaluate(dataset,out)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','evaluate']);p.add_argument('--dataset',type=Path,default=ROOT/'experiments/factor-sweep-v1');p.add_argument('--output',type=Path);a=p.parse_args()
 if a.mode=='prepare':prepare(a.dataset)
 elif a.output is None:p.error('--output required')
 elif a.mode=='run':run(a.dataset,a.output)
 else:evaluate(a.dataset,a.output)
