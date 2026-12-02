#!/usr/bin/env python3
"""Plot controlled contrasts from verified presentation-factor results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/hpc-presentation-factors-v1'


def main():
 s=json.loads((OUT/'presentation-factors-41351229/summary.json').read_text())['test']
 for name,title,keys,labels in [
  ('context','Surrounding context',['full_baseline','masked'],['Full map','Surroundings masked']),
  ('target_size','Marked-region size',['small_centered','large_centered'],['65 × 65 region','325 × 325 region'])]:
  values=[100*s[k]['accuracy'] for k in keys];fig,ax=plt.subplots(figsize=(5,4));bars=ax.bar(labels,values,color=['#4c72b0','#dd8452'],width=.55)
  ax.bar_label(bars,labels=[f'{v:.1f}%' for v in values],padding=4);ax.set(title=title,ylabel='Accuracy (%)',ylim=(0,100));ax.spines[['top','right']].set_visible(False);fig.tight_layout()
  for ext in ['png','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=180)
  plt.close(fig)
 fig,ax=plt.subplots(figsize=(5,4));keys=['full_low','full_baseline','full_high'];x=[s[k]['mean_visual_tokens'] for k in keys];y=[100*s[k]['accuracy'] for k in keys]
 ax.plot(x,y,'o-',color='#4c72b0')
 for xx,yy in zip(x,y):ax.annotate(f'{yy:.1f}%',(xx,yy),xytext=(0,9),textcoords='offset points',ha='center')
 ax.set(title='Full-map resolution trade-off',xlabel='Visual tokens',ylabel='Accuracy (%)',ylim=(0,100),xticks=x);ax.spines[['top','right']].set_visible(False);fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/f'resolution_tokens.{ext}',dpi=180)
 plt.close(fig)


if __name__=='__main__':main()
