#!/usr/bin/env python3
"""Insert traceable representative input/raw-output examples in the README log."""
import html,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPECS=[
('Step 1','grid-localization-v1','hpc-grid-localization-v1/grid-localization-40939306'),
('Step 1','color-matching-v1','hpc-color-matching-v1/color-matching-40944345'),
('Step 2','marker-color-control-v1','hpc-marker-color-control-v1/marker-color-control-40947249'),
('Step 3','marker-available-color-v1','hpc-marker-available-color-v1/marker-available-color-40949906'),
('Step 4','crop-color-matching-v1','hpc-crop-color-matching-v1/crop-color-matching-40957950'),
('Step 5','plain-patch-matching-v1','hpc-plain-patch-matching-v1/plain-patch-matching-40967775'),
('Step 6','resolution-color-matching-v1','hpc-resolution-color-matching-v1/resolution-color-matching-41029953'),
('Step 7','color-sft-v1','hpc-color-sft-v1/color-sft-41030911'),
('Step 8','color-sft-v1','hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-*'),
('Step 9','trained-resolution-v1','hpc-trained-resolution-v1/trained-resolution-41050824/*'),
('Step 10','global-local-v1','hpc-global-local-v1/global-local-41054765'),
('Step 11','global-local-original-prompt-v1','hpc-global-local-original-prompt-v1/global-local-original-prompt-41069415'),
('Meeting follow-up','presentation-factors-v1','hpc-presentation-factors-v1/presentation-factors-41351229'),
('Fixed-zoom validation','fresh-zoom-v3','hpc-fresh-zoom-v3/fresh-zoom-41352264'),
('Expanded factor comparison','factor-sweep-v1','hpc-factor-sweep-v1/factor-sweep-41366118'),
('Numerical legend-reading sanity','numerical-reading-v1','hpc-numerical-reading-v1/numerical-reading-41367688'),
('Numerical-reading collapse','legend-label-check-v1','hpc-legend-label-check-v1/legend-label-check-41389024'),
('Earlier synthetic experiment','structured-sft-v1','hpc-sft-v1/sft-pilot-40773765'),
]


def clean(value):return html.escape(str(value)).replace('|','&#124;').replace('\n','<br>')


def build():
 sections={};audit=[]
 for heading,dataset,pattern in SPECS:
  folder=ROOT/'experiments'/dataset;m=json.loads((folder/'manifest.json').read_text());entries=m.get('entries',m.get('examples'))
  candidates=[e for e in entries if e.get('split')=='test'] or entries
  first=candidates[0];pid=first.get('point_id') or re.sub(r'-(?:baseline|high|red|magenta|blue|full|crop|patch)$','',first['id'])
  if first.get('point_id'):chosen=[e for e in candidates if e.get('point_id')==pid]
  elif dataset=='structured-sft-v1':chosen=[first]
  else:chosen=[e for e in candidates if re.sub(r'-(?:baseline|high|red|magenta|blue|full|crop|patch)$','',e['id'])==pid]
  raw=[]
  for run in sorted((ROOT/'analysis').glob(pattern)):
   f=run/'responses.jsonl'
   if not f.exists():continue
   for line in f.read_text().splitlines():
    r=json.loads(line);raw.append((run,r))
  if not raw:
   sections.setdefault(heading,[]).append('**Representative input (not a model result):** this run has no locally downloaded raw output yet.\n\n'+f'<img src="experiments/{dataset}/{first["image"]}" width="360" alt="Prepared input">\n\nNo model output is shown or invented.\n');continue
  text=f'**Saved example — `{pid}` ({"test" if first.get("split")=="test" else "development/source example"}).** Illustrative input and raw output, not an aggregate result or a selected success.\n\n'
  prompt=m.get('prompt')
  if prompt:text+='> '+prompt.replace('\n','\n> ')+'\n\n'
  text+='| Condition | Actual input image(s) | Raw model output | Reference |\n|---|---|---|---|\n'
  for e in chosen:
   matches=[(run,r) for run,r in raw if r.get('id',r.get('example_id'))==e['id']]
   if not matches:continue
   images=e.get('images') or ([e['clean_image'],e['image']] if 'clean_image' in e else [e['image']])
   for path in images:assert (folder/path).is_file(),path
   display='<br>'.join(f'<img src="experiments/{dataset}/{p}" width="260" alt="Actual model input">' for p in images)
   outputs=[]
   for run,r in matches:
    tag=r.get('backend') or (run.name if len({rr.name for rr,_ in matches})>1 else 'model')
    if heading=='Step 8':tag=run.name+': '+tag
    outputs.append(f'{clean(tag)}: <code>{clean(r["raw_response"])}</code>')
    audit.append(dict(section=heading,example_id=e['id'],images=[str((folder/p).relative_to(ROOT)) for p in images],raw_file=str((run/'responses.jsonl').relative_to(ROOT)),backend=tag,raw_response=r['raw_response']))
   reference=e.get('answer',e.get('target','See reference file'))
   if isinstance(reference,dict):reference=json.dumps(reference,separators=(',',':'))
   text+='| '+clean(e.get('case',e.get('condition',e['id'])))+' | '+display+' | '+'<br>'.join(outputs)+' | '+clean(reference)+' |\n'
  text+='\nSource: '+', '.join(f'[{str((run/"responses.jsonl").relative_to(ROOT))}]({str((run/"responses.jsonl").relative_to(ROOT))})' for run in dict.fromkeys(run for run,r in raw))+'\n'
  sections.setdefault(heading,[]).append(text)
 p=ROOT/'README.md';s=p.read_text();s=re.sub(r'\n<!-- BEGIN SAVED EXAMPLES -->.*?<!-- END SAVED EXAMPLES -->\n','\n',s,flags=re.S)
 parts=re.split(r'(?=^## )',s,flags=re.M)
 for i,part in enumerate(parts):
  title=part.split('\n',1)[0]
  for prefix,examples in sections.items():
   if title.startswith('## '+prefix) and (prefix!='Step 1' or title.startswith('## Step 1 —')):
    # Avoid matching Step 1 with Step 10/11, etc.
    if prefix.startswith('Step ') and not title.startswith('## '+prefix+' —'):continue
    parts[i]=part.rstrip()+'\n\n<!-- BEGIN SAVED EXAMPLES -->\n### Representative saved inputs and outputs\n\n'+ '\n'.join(examples)+'\n<!-- END SAVED EXAMPLES -->\n\n';break
 p.write_text(''.join(parts));out=ROOT/'analysis/readme_examples';out.mkdir(exist_ok=True);(out/'provenance.json').write_text(json.dumps(audit,indent=2)+'\n')
 print('Inserted saved examples for',len(sections),'experiment sections; traced',len(audit),'raw responses.')


def older_examples():
 specs=[('Component diagnostics','analysis/hpc-component-v1/components-40743850/source-001/responses.jsonl','color_a',['experiments/component-diagnostics-v1/images/source-001-clean_image.png','experiments/component-diagnostics-v1/images/source-001-image.png']),
 ('Structured representation prototype','analysis/hpc-structured-v1/structured-40767716/source-001/responses.jsonl','clear_image',['experiments/controlled-v1/clean/source-001-clear.png','experiments/controlled-v1/points/source-001-clear-pair-000.png']),
 ('Arithmetic sanity','analysis/hpc-arithmetic-v1/arithmetic-40744514/responses.jsonl',None,[])]
 blocks=[]
 for title,path,task,images in specs:
  rs=[json.loads(x) for x in (ROOT/path).read_text().splitlines()];r=next(x for x in rs if task is None or x.get('task')==task)
  blocks.append('**'+title+' — saved development example**\n')
  for image in images:
   assert (ROOT/image).is_file(),image
   blocks.append(f'<img src="{image}" width="320" alt="Actual supplied image">\n')
  if not images:blocks.append('Text-only task; no image was supplied.\n')
  prompt=r.get('prompt') or r.get('rendered_prompt','')
  blocks.append('<details><summary>Saved prompt / rendered input</summary>\n\n```text\n'+prompt+'\n```\n</details>\n')
  blocks.append('Actual model output:\n\n```text\n'+r['raw_response']+'\n```\n\n[Raw record]('+path+')\n')
 p=ROOT/'README.md';text=p.read_text();a=text.index('## Completed evidence');b=text.index('## Checks',a)
 section=text[a:b];section=re.sub(r'\n<!-- BEGIN OLDER EXAMPLES -->.*?<!-- END OLDER EXAMPLES -->\n','\n',section,flags=re.S)
 section+='\n<!-- BEGIN OLDER EXAMPLES -->\n### Earlier synthetic input/output examples\n\n'+'\n'.join(blocks)+'\n<!-- END OLDER EXAMPLES -->\n\n';p.write_text(text[:a]+section+text[b:])


if __name__=='__main__':
 build()
 older_examples()
