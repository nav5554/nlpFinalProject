"""Render the locked eight-pass comparison with paired uncertainty."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

folder=Path(__file__).resolve().parent/'test'
manifest=json.loads((folder/'manifest.json').read_text())
methods=['confidence_counts','confidence_adjacent','confidence_spacing','mlp_counts','mlp_plain','lr_plain']
labels=['Confidence + counts','Defer identical neighbors','Space out all neighbors',
        'MLP + counts','Original MLP','Logistic regression']
with (folder/'differences.csv').open() as f:
    values={(r['method'],r['metric']):r for r in csv.DictReader(f) if r['baseline']=='confidence_plain'}
with (folder/'results.csv').open() as f:
    baseline=next(r for r in csv.DictReader(f) if r['method']=='confidence_plain')
assert json.loads((folder.parent/'selection.json').read_text())['selected']==methods[0]
ink='#182B3A'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,
                     'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(1,3,figsize=(12.4,5.35))
fig.subplots_adjust(left=.208,right=.975,bottom=.24,top=.705,wspace=.30)
fig.text(.035,.905,'How does each decoder compare with confidence-first?',weight='bold',size=17)
fig.text(.035,.843,f"WikiText-2 test   •   {manifest['sentences']} missing sentences from {manifest['articles']} articles   •   {manifest['masked_tokens']:,} hidden tokens   •   8 passes per method",size=11)
panels=[('repeat3_pct','Repeated trigrams','Lower is better',2),
        ('exact_pct','Exact recovery','Higher is better',2),('bertscore','BERTScore F1','Higher is better',3)]
for col,(metric,title,direction,prec) in enumerate(panels):
    ax=axes[col]
    ax.axvline(0,color='#63717E',lw=1,ls='--',zorder=0)
    ax.set_yticks(np.arange(len(labels)),labels if col==0 else ['']*len(labels))
    ax.set_ylim(len(labels)-.5,-.5)
    ax.tick_params(axis='both',length=0,pad=7)
    ax.set_title(title+'\n'+direction,fontsize=11,fontweight='bold',pad=13)
    for i,method in enumerate(methods):
        r=values[method,metric]
        change=float(r['change'])
        low,high=float(r['low95']),float(r['high95'])
        color='#086E62' if i==0 else '#365B79'
        ax.plot([low,high],[i,i],lw=2,color=color,solid_capstyle='round')
        ax.scatter(change,i,s=43,facecolor=color,edgecolor='white',linewidth=.7,zorder=3)
    ax.margins(x=.12)
    ax.locator_params(axis='x',nbins=5)
    ax.grid(axis='y',color='#E6E9EB',lw=.75)
    ax.set_axisbelow(True)
    ax.axhspan(-.45,.45,color='#E4F3F0',zorder=-1)
    reference=float(baseline[metric])
    unit='percentage points' if col<2 else 'raw F1'
    suffix='%' if col<2 else ''
    ax.set_xlabel(f"Change in {unit}\nBaseline {reference:.{prec}f}{suffix}",labelpad=9,size=9)
axes[0].get_yticklabels()[0].set_weight('bold')
fig.text(.035,.033,'Dots show differences from confidence-first. Bars show paired 95% article-bootstrap intervals. The highlighted rule was chosen on validation.',size=9.5)
fig.savefig(folder/'comparison.png',dpi=175,bbox_inches='tight')
