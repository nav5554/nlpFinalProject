"""Create the two-panel validation figure using saved counts."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root/'shuffle.csv').open() as f:
    control = {r['method']:r for r in csv.DictReader(f) if int(r['trim_each_end'])==0}
with (root/'results.csv').open() as f:
    results = {(r['policy'],r['rule']):r for r in csv.DictReader(f)}

plt.rcParams.update({'font.size':10,'text.color':'#1F303F','axes.labelcolor':'#314353',
                     'xtick.color':'#40505B','ytick.color':'#40505B','font.family':'DejaVu Sans'})
fig,(left,right) = plt.subplots(1,2,figsize=(11,4.8))
fig.subplots_adjust(left=.127,right=.98,bottom=.225,top=.72,wspace=.47)
fig.text(.025,.915,'What does a token match tell us?',fontsize=17,weight='bold')
fig.text(.025,.849,'WikiText-2 validation   •   48 missing sentences from 17 articles   •   1,991 masked tokens   •   8 passes per method',fontsize=10)
for ax in (left,right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E5EAED')
    ax.set_ylim(-.65,2.65)

methods=['confidence_plain','lr_plain','mlp_plain']
positions=np.array([2,1,0])
baseline=[float(control[m]['expected_shuffled_hits']) for m in methods]
above=[float(control[m]['excess_hits']) for m in methods]
left.set_title('Exact matches by ranking method',loc='left',fontsize=12,weight='bold',pad=13)
left.barh(positions,baseline,color='#CBD6E0',height=.48,label='Expected after shuffling')
left.barh(positions,above,left=baseline,color='#157568',height=.48,label='Above that expectation')
for y,a,b in zip(positions,baseline,above):
    left.text(a/2,y,f'{a:.1f}',ha='center',va='center',size=9)
    left.text(a+b/2,y,f'+{b:.1f}',ha='center',va='center',size=9,color='white',weight='bold')
    left.text(a+b+2,y,str(round(a+b)),va='center',size=10,weight='bold')
left.set_yticks(positions,['Confidence','Logistic reg.','MLP'])
left.set_xlim(0,150)
left.set_xticks([0,30,60,90,120,150])
left.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.47,-.15),fontsize=8.5,
            handlelength=1.2,columnspacing=1.1)
right.set_title('Repetition in the MLP’s fills',loc='left',fontsize=12,weight='bold',pad=13)
for shift,metric,label,c in [(.145,'repeat_pct','Identical neighbors','#B65122'),
                             (-.145,'repeated_trigram_pct','Repeated three-token sequences','#345E89')]:
    values=[float(results['mlp',r][metric]) for r in ('plain','duplicate','spacing')]
    right.barh(positions+shift,values,height=.245,color=c,label=label)
    for y,v in zip(positions+shift,values):
        right.text(v+.7,y,f'{v:.1f}%',ha='left',va='center',size=9)
right.set_yticks(positions,['Original','Defer identical\nneighbors','Defer all\nneighbors'])
right.set_xlim(0,58)
right.set_xticks([0,10,20,30,40,50])
right.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.46,-.15),fontsize=8.5,
             handlelength=1.2,columnspacing=1.1)
fig.text(.025,.033,'The shuffle control preserves each fill’s token counts. Deferral changes which guesses are committed together, with the same quota per pass.',size=9)
fig.savefig(root/'validation.png',dpi=190,bbox_inches='tight')
