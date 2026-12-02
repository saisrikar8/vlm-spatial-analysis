#!/usr/bin/env python3
"""Change only legend numbers on fixed synthetic crops."""
import json
from pathlib import Path
from color_matching import ROOT,sha,dump,table
from prepare_numerical_reading import PROMPT


def prepare():
 from PIL import Image,ImageDraw,ImageFont
 source=ROOT/'experiments/numerical-reading-v1';out=ROOT/'experiments/legend-label-check-v1'
 if out.exists():raise ValueError('Choose new dataset')
 m=json.loads((source/'manifest.json').read_text());out.mkdir(parents=True);(out/'images').mkdir()
 try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
 except OSError:font=ImageFont.truetype('DejaVuSans.ttf',22)
 values=m['values'];shifted=values[1:]+values[:1];entries=[]
 for e in m['entries']:
  if e['condition']!='crop':continue
  assert sha(source/e['image'])==e['image_sha256']
  original=Image.open(source/e['image']).convert('RGB');changed=original.copy();d=ImageDraw.Draw(changed);d.rectangle((0,590,794,624),fill='white')
  for i,value in enumerate(shifted):d.text((35+i*128+42,604),str(value),font=font,fill='black',anchor='mm')
  assert original.crop((0,0,795,590)).tobytes()==changed.crop((0,0,795,590)).tobytes()
  for condition,im in [('original',original),('relabeled',changed)]:
   target=values.index(int(e['answer']));answer=values[target] if condition=='original' else shifted[target]
   row=dict(e,id=e['point_id']+'-'+condition,condition=condition,answer=str(answer),reference_value=answer,red_swatch_label=60 if condition=='original' else 10,image=f"images/{e['point_id']}-{condition}.png")
   im.save(out/row['image']);row['image_sha256']=sha(out/row['image']);entries.append(row)
 dump(out/'manifest.json',dict(experiment='legend_label_check_v1',synthetic=True,prompt=PROMPT,original_labels=values,relabeled_labels=shifted,entries=entries))
 identity=json.loads((source/'frozen_protocol.json').read_text());identity.update(calls=96,task='Fixed crop colors and marker; only legend number labels change. No significance/permutation test.');dump(out/'frozen_protocol.json',identity);table(out/'answer_key.csv',entries)
 print('Prepared 24 paired crops; only number-label region changes.')


if __name__=='__main__':prepare()
