#!/usr/bin/env python3
"""Download source-disjoint maps and freeze a 5x zoom evaluation, no model selection."""
import json,random
from pathlib import Path
from collections import Counter
from color_matching import ROOT,sha,dump,table
from plain_patch_matching import PROMPT
from get_ilamb_data import Client


def prepare(out):
 import numpy as np
 from PIL import Image,ImageDraw,ImageFont
 if out.exists():raise ValueError('Choose new output directory')
 used=set();audited=[];hashes=set()
 for p in (ROOT/'data').glob('*/manifest.json'):
  audited.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
  for e in json.loads(p.read_text()).get('figures',[]):
   used.add(e['source_group'])
   for k in ['image_sha256','legend_sha256']:
    if e.get(k):hashes.add(e[k])
 used|={e['source_group'] for e in json.loads((ROOT/'data/ilamb-gridded-v2/alignment.json').read_text())['records']}
 catalog=ROOT/'data/ilamb-gridded-v2/catalog.json';c=json.loads(catalog.read_text());groups={}
 for e in c['figures']:
  if e['source_group'] not in used and e['plot']=='timeint' and e['region']=='global' and e['model']=='Benchmark':groups.setdefault(e['source_group'],e)
 keys=sorted(groups);random.Random(20261115).shuffle(keys);rng=random.Random(20261116)
 out.mkdir(parents=True);(out/'sources').mkdir();(out/'images').mkdir()
 plan=dict(status='collecting_no_inference',seed=20261115,excluded_groups=sorted(used),audited_manifests=audited,catalog_sha256=sha(catalog),candidate_order=keys,
  source_count=8,points_per_source=8,rule='First eight maps of width 750 and height 300..375, padded without resampling to a 375-high panel with sufficient stable colored points; no model-output selection. RGB task, no geographic/land claim.',prompt=PROMPT,conditions=['full','crop'])
 dump(out/'collection_plan.json',plan);client=Client(.2);plans=[];accepted=[];failures=[]
 try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
 except OSError:font=ImageFont.truetype('DejaVuSans.ttf',22)
 for key in keys:
  e=groups[key];index=len(accepted);tag='candidate-'+__import__('hashlib').sha256(key.encode()).hexdigest()[:12];mp=out/'sources'/f'{tag}-map.png';lp=out/'sources'/f'{tag}-legend.png'
  try:
   client.png(e['image_url'],mp);client.png(e['legend_url'],lp)
   if sha(mp) in hashes:raise ValueError('Duplicate earlier map hash')
   map_image=Image.open(mp).convert('RGBA');legend=Image.open(lp).convert('RGBA')
   if (map_image.width!=750 or not 300<=map_image.height<=375) or legend.width>750 or legend.height>100:raise ValueError('Outside frozen layout limits')
   clean=Image.new('RGB',(750,475),'white');clean.paste(map_image,(0,0),map_image);clean.paste(legend,((750-legend.width)//2,375),legend)
   a=np.asarray(clean);candidates=[]
   for y in range(18,357,4):
    for x in range(18,732,4):
     if min(x%125,125-x%125)<18 or min(y%(375/4),375/4-y%(375/4))<18:continue
     p=a[y-2:y+3,x-2:x+3].astype(float)
     if (np.ptp(p,axis=2)>8).all() and p.std(axis=(0,1)).max()<18:candidates.append((x,y))
   rng.shuffle(candidates);selected=[]
   for x,y in candidates:
    if all((x-u)**2+(y-v)**2>=16**2 for u,v in selected):selected.append((x,y))
    if len(selected)==8:break
   if len(selected)!=8:raise ValueError('Insufficient admissible points')
   pool=np.unique(a[:375].reshape(-1,3),axis=0).astype(float);pool=pool[np.ptp(pool,axis=1)>8];local=[];labels=[str(i%6+1) for i in range(8)];rng.shuffle(labels)
   for pi,((x,y),label) in enumerate(zip(selected,labels)):
    rgb=a[y,x].astype(float);colors=[rgb]
    for _ in range(5):
     distances=np.min(np.stack([np.linalg.norm(pool-v,axis=1) for v in colors]),axis=0);j=int(np.argmax(distances))
     if distances[j]<35:raise ValueError('Insufficient swatch separation')
     colors.append(pool[j])
    choices=colors[1:];rng.shuffle(choices);choices.insert(int(label)-1,rgb)
    local.append(dict(point_id=f'{tag}-point{pi:02d}',source_group=key,split='test',x=x,y=y,answer=label,reference_rgb=rgb.astype(int).tolist(),swatches=[[int(v) for v in c] for c in choices]))
   clean_path=f'sources/{tag}-clean.png';clean.save(out/clean_path)
   for p in local:p['source_image']=clean_path;p['source_sha256']=sha(out/clean_path)
   plans.extend(local);accepted.append(dict(source_group=key,map_url=e['image_url'],legend_url=e['legend_url'],map_sha256=sha(mp),legend_sha256=sha(lp),clean_image=clean_path))
   dump(out/'collection_status.json',dict(accepted=accepted,failures=failures));print('Accepted',index+1,key,flush=True)
   if len(accepted)==8:break
  except Exception as error:
   failures.append(dict(source_group=key,error=str(error)));dump(out/'collection_status.json',dict(accepted=accepted,failures=failures));print('Excluded',key,str(error),flush=True)
 if len(accepted)!=8:raise ValueError('Could not fill frozen eight-source sample; do not infer')
 entries=[]
 for p in plans:
  clean=Image.open(out/p['source_image']).convert('RGB');full=Image.new('RGB',(795,625),'white');full.paste(clean,(45,45));d=ImageDraw.Draw(full)
  for col in range(7):d.line((45+col*125,45,45+col*125,420),fill='#555555',width=1)
  for row in range(5):d.line((45,45+round(row*375/4),795,45+round(row*375/4)),fill='#555555',width=1)
  for col in range(6):d.text((45+col*125+62,23),chr(65+col),font=font,fill='black',anchor='mm')
  for row in range(4):d.text((23,45+(row+.5)*375/4),str(row+1),font=font,fill='black',anchor='mm')
  x,y=p['x']+45,p['y']+45;d.ellipse((x-8,y-8,x+8,y+8),outline='white',width=4);d.ellipse((x-7,y-7,x+7,y+7),outline='red',width=3)
  for i,rgb in enumerate(p['swatches']):
   left=35+i*128;d.rectangle((left,535,left+85,585),fill=tuple(rgb),outline='black',width=1);d.text((left+42,604),str(i+1),font=font,fill='black',anchor='mm')
  crop=full.copy();crop.paste('white',(0,0,795,520));crop.paste(full.crop((x-32,y-32,x+33,y+33)).resize((325,325),Image.Resampling.NEAREST),(235,90))
  assert full.getpixel((x,y))==crop.getpixel((397,252))==tuple(p['reference_rgb'])
  assert full.crop((0,520,795,625)).tobytes()==crop.crop((0,520,795,625)).tobytes()
  for condition,im in [('full',full),('crop',crop)]:
   q=dict(p,id=p['point_id']+'-'+condition,condition=condition,image=f"images/{p['point_id']}-{condition}.png");im.save(out/q['image']);q['image_sha256']=sha(out/q['image']);entries.append(q)
 dump(out/'manifest.json',dict(experiment='fresh_zoom_v1',prompt=PROMPT,collection_plan_sha256=sha(out/'collection_plan.json'),sources=accepted,failures=failures,entries=entries))
 table(out/'answer_key.csv',entries);print('Frozen',len(entries),'images across 8 new source groups.')


if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'experiments/fresh-zoom-v3');a=p.parse_args();prepare(a.output)
