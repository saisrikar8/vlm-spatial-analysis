#!/usr/bin/env python3
"""Render known-value synthetic maps for inference-only numerical reading."""
import json,random
from pathlib import Path
from color_matching import ROOT,sha,dump,table
PROMPT=('Read the numerical value at the CENTER of the red circular marker using the color legend. '
        'Each cell has exactly one of the six values labeled on the legend. '
        'Return only the numerical value, with no explanation. Ignore the marker outline color.')
COLORS=[(49,54,149),(69,117,180),(116,173,209),(171,217,164),(253,174,97),(215,48,39)]
VALUES=[10,20,30,40,50,60]


def prepare(out):
 from PIL import Image,ImageDraw,ImageFont
 if out.exists():raise ValueError('Choose new dataset')
 rng=random.Random(20261115);out.mkdir(parents=True);(out/'images').mkdir();entries=[]
 try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
 except OSError:font=ImageFont.truetype('DejaVuSans.ttf',22)
 # 24 independent rendered fields, one point each, four examples per target value.
 targets=list(range(6))*4;rng.shuffle(targets)
 for index,target in enumerate(targets):
  field=[[rng.randrange(6) for _ in range(12)] for _ in range(6)];row=rng.randrange(6);col=rng.randrange(12);field[row][col]=target
  full=Image.new('RGB',(795,625),'white');d=ImageDraw.Draw(full)
  for r in range(6):
   for c in range(12):d.rectangle((37+c*60,55+r*60,96+c*60,114+r*60),fill=COLORS[field[r][c]])
  x,y=67+col*60,85+row*60;d.ellipse((x-8,y-8,x+8,y+8),outline='white',width=4);d.ellipse((x-7,y-7,x+7,y+7),outline='red',width=3)
  for i,(rgb,value) in enumerate(zip(COLORS,VALUES)):
   left=35+i*128;d.rectangle((left,535,left+85,585),fill=rgb,outline='black');d.text((left+42,604),str(value),font=font,fill='black',anchor='mm')
  crop=full.copy();crop.paste('white',(0,0,795,520));crop.paste(full.crop((x-32,y-32,x+33,y+33)).resize((325,325),Image.Resampling.NEAREST),(235,90))
  assert full.getpixel((x,y))==crop.getpixel((397,252))==COLORS[target]
  assert full.crop((0,520,795,625)).tobytes()==crop.crop((0,520,795,625)).tobytes()
  for condition,im in [('full',full),('crop',crop)]:
   e=dict(id=f'field{index:02d}-{condition}',point_id=f'field{index:02d}',source_group=f'synthetic-field-{index:02d}',condition=condition,answer=str(VALUES[target]),reference_value=VALUES[target],field=field,point_row=row,point_column=col,image=f'images/field{index:02d}-{condition}.png')
   im.save(out/e['image']);e['image_sha256']=sha(out/e['image']);entries.append(e)
 dump(out/'manifest.json',dict(experiment='numerical_reading_v1',synthetic=True,prompt=PROMPT,values=VALUES,colors=COLORS,seed=20261115,entries=entries))
 adapter=ROOT/'analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-joint';meta=json.loads((adapter/'run.json').read_text());dump(out/'frozen_protocol.json',dict(training_metadata_sha256=sha(adapter/'run.json'),adapter_sha256=meta['adapter_sha256'],prompt=PROMPT,fields=24,calls=96,task='Exact discrete legend-value extraction; not continuous interpolation or real-map validation.'))
 (out/'preview.html').write_text('<html><body>'+''.join(f'<p>{e["id"]}</p><img src="{e["image"]}">' for e in entries[:6])+'</body></html>')
 table(out/'answer_key.csv',entries);print('Prepared 24 synthetic fields × two views; 96 base/joint calls.')


if __name__=='__main__':prepare(ROOT/'experiments/numerical-reading-v1')
