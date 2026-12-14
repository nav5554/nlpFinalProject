"""Plot the fixed-budget pilot from results.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
with (out/'results.csv').open() as file:
    rows = [r for r in csv.DictReader(file) if r['version']=='milestone']
initial = next(r for r in rows if r['policy']=='one_shot')
fig, axes = plt.subplots(1, 2, figsize=(9,4.5), layout='constrained')
for ax, metric, title in zip(axes, ['accuracy_pct','repetition_pct'],
                             ['Original tokens recovered (%)','Adjacent token pairs repeated (%)']):
    for policy,label,color,marker in [('confidence','Confidence-first','#26628A','o'),
                                     ('lr','Logistic regression','#AC5F04','s'),
                                     ('mlp','MLP (64 units per layer)','#007860','^')]:
        selected = sorted([initial]+[r for r in rows if r['policy']==policy],key=lambda r:float(r['mean_passes']))
        ax.plot([float(r['mean_passes']) for r in selected],[float(r[metric]) for r in selected],
                marker=marker,markersize=5,color=color,lw=1.8,label=label)
    ax.scatter([1],[float(initial[metric])],color='#282D33',zorder=4)
    ax.set_xscale('log',base=2)
    ax.set_xticks([1,2,4,8,32],['1','2','4','8','32'])
    ax.set_xlabel('Unmasking passes per sentence')
    ax.set_title(title,fontsize=12,loc='left')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False,loc='lower left',fontsize=8)
fig.suptitle('Whole-sentence infilling on 48 WikiText-2 validation passages',fontsize=14,weight='bold')
fig.savefig(out/'fixed_passes.png',dpi=180,bbox_inches='tight')
