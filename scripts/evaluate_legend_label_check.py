#!/usr/bin/env python3
"""Fixed base vs saved-joint evaluation on new source groups; no training."""
from contextlib import nullcontext
import argparse,json,re,statistics
from pathlib import Path
from color_matching import ROOT,MODEL,REVISION,sha,dump,table
from prepare_numerical_reading import PROMPT
from resolution_color_matching import input_record
GENERATION=dict(do_sample=False,num_beams=1,repetition_penalty=1.,max_new_tokens=16,use_cache=True)


def evaluate(dataset,out):
 m=json.loads((dataset/'manifest.json').read_text());meta=json.loads((out/'run.json').read_text());assert meta['manifest_sha256']==sha(dataset/'manifest.json')
 raw=[json.loads(x) for x in (out/'responses.jsonl').read_text().splitlines()];index={(r['id'],r['backend']):r for r in raw}
 if len(index)!=len(raw) or set(index)-{(e['id'],b) for e in m['entries'] for b in ['base','joint']}:raise ValueError('Unexpected response membership')
 rows=[]
 for e in m['entries']:
  for backend in ['base','joint']:
   r=index.get((e['id'],backend),{});p=r.get('raw_response','').strip();valid=r.get('status')=='ok' and re.fullmatch(r'-?\d+(?:\.\d+)?',p) is not None
   rows.append(dict(id=e['id'],point_id=e['point_id'],source_group=e['source_group'],condition=e['condition'],backend=backend,reference=e['answer'],prediction=p,valid=valid,correct=valid and abs(float(p)-float(e['answer']))<=1e-6,absolute_error=abs(float(p)-float(e['answer'])) if valid else None,visual_tokens=r.get('visual_tokens'),raw_response=r.get('raw_response','')))
 table(out/'answers.csv',rows);summary={}
 for backend in ['base','joint']:
  summary[backend]={}
  for c in ['original','relabeled']:
   rs=[r for r in rows if r['backend']==backend and r['condition']==c];summary[backend][c]=dict(n=len(rs),correct=sum(r['correct'] for r in rs),valid=sum(r['valid'] for r in rs),accuracy=statistics.mean(r['correct'] for r in rs),per_source={g:dict(n=len(gs:=[r for r in rs if r['source_group']==g]),correct=sum(r['correct'] for r in gs)) for g in sorted({r['source_group'] for r in rs})})
 pairs=[]
 for backend in ['base','joint']:
  for pid in dict.fromkeys(e['point_id'] for e in m['entries']):
   g={r['condition']:r for r in rows if r['point_id']==pid and r['backend']==backend};pairs.append(dict(point_id=pid,backend=backend,source_group=g['original']['source_group'],original_prediction=g['original']['prediction'],relabeled_prediction=g['relabeled']['prediction'],original_correct=g['original']['correct'],relabeled_correct=g['relabeled']['correct']))
 table(out/'paired_answers.csv',pairs)
 for backend in ['base','joint']:
  for condition in ['original','relabeled']:
   errors=[r['absolute_error'] for r in rows if r['backend']==backend and r['condition']==condition and r['valid']]
   summary[backend][condition]['mae_valid']=statistics.mean(errors) if errors else None
 dump(out/'summary.json',summary);print(json.dumps(summary))


def run(dataset,adapter,out):
 import torch,time,os,importlib.metadata
 from PIL import Image
 from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,set_seed
 from peft import PeftModel
 if out.exists():raise ValueError('Choose new run path')
 m=json.loads((dataset/'manifest.json').read_text());assert m['prompt']==PROMPT
 identity=json.loads((dataset/'frozen_protocol.json').read_text())
 if sha(adapter/'run.json')!=identity['training_metadata_sha256']:raise ValueError('Adapter provenance changed')
 for name,digest in identity['adapter_sha256'].items():
  if sha(adapter/'adapter'/name)!=digest:raise ValueError('Adapter file changed')
 for e in m['entries']:
  if sha(dataset/e['image'])!=e['image_sha256']:raise ValueError('Input changed')
 out.mkdir(parents=True);set_seed(20261115);meta=dict(status='loading',manifest_sha256=sha(dataset/'manifest.json'),protocol_sha256=sha(dataset/'frozen_protocol.json'),script_sha256=sha(__file__),model=MODEL,revision=REVISION,prompt=PROMPT,generation=GENERATION,processor=dict(min_pixels=3136,max_pixels=1003520),gpu=torch.cuda.get_device_name(0),job_id=os.getenv('SLURM_JOB_ID'),packages={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','pillow','accelerate']});dump(out/'run.json',meta)
 processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION,min_pixels=3136,max_pixels=1003520)
 base=Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa')
 model=PeftModel.from_pretrained(base,str(adapter/'adapter'),is_trainable=False).eval()
 for p in model.parameters():p.requires_grad_(False)
 with (out/'responses.jsonl').open('x') as stream:
  for backend in ['base','joint']:
   with (model.disable_adapter() if backend=='base' else nullcontext()):
    entries=m['entries'];order=[]
    for i in range(0,len(entries),2):order.extend(entries[i:i+2] if (i//2)%2==0 else entries[i:i+2][::-1])
    for e in order:
     with Image.open(dataset/e['image']) as im:image=im.convert('RGB')
     inputs,info=input_record(processor,image,PROMPT);record=dict(id=e['id'],backend=backend,**info);generated=None
     try:
      inputs=inputs.to(model.device);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
      with torch.inference_mode():generated=model.generate(**inputs,**GENERATION)
      torch.cuda.synchronize();record.update(status='ok',raw_response=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0],generation_seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
     except torch.cuda.OutOfMemoryError as error:record.update(status='oom',raw_response='',error=str(error))
     finally:del inputs,generated;torch.cuda.empty_cache()
     stream.write(json.dumps(record)+'\n');stream.flush();print(backend,e['id'],record['status'],flush=True)
 meta['status']='finished';dump(out/'run.json',meta);evaluate(dataset,out)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=ROOT/'experiments/legend-label-check-v1');p.add_argument('--adapter-root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--evaluate',action='store_true');a=p.parse_args()
 if a.evaluate:evaluate(a.dataset,a.output)
 elif a.adapter_root is None:p.error('--adapter-root required')
 else:run(a.dataset,a.adapter_root,a.output)
